# Fixed Continual Learning Code with Proper Device Handling
# This version resolves the CPU/GPU device mismatch issues

from avalanche.benchmarks.classic import SplitMNIST
from avalanche.evaluation.metrics import forgetting_metrics, accuracy_metrics,\
    loss_metrics, timing_metrics, cpu_usage_metrics, StreamConfusionMatrix,\
    disk_usage_metrics, gpu_usage_metrics
from avalanche.models import SimpleMLP
from avalanche.logging import InteractiveLogger, TextLogger, TensorboardLogger
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training import Naive
from wandb_logger import WandBLogger

from torch.optim import SGD
from torch.nn import CrossEntropyLoss
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

# Import the DEVICE-FIXED Fisher Information analysis functions
from fisher_info_analysis import (
    compute_fisher_information_matrix, 
    extract_experience_data,
    visualize_fisher_information,
    analyze_parameter_sensitivity,
    create_detailed_parameter_analysis,
    save_fisher_information,
    test_experience_data_access
)

def setup_experiment():
    """Setup the benchmark and model"""
    benchmark = SplitMNIST(n_experiences=5, return_task_id=False, seed=42)
    
    # MODEL CREATION
    model = SimpleMLP(num_classes=benchmark.n_classes)
    
    # DEFINE THE EVALUATION PLUGIN and LOGGERS
    tb_logger = WandBLogger(project_name="avalanche_tut_!", run_name="run_1")
    text_logger = TextLogger(open('log.txt', 'a'))
    interactive_logger = InteractiveLogger()
    
    eval_plugin = EvaluationPlugin(
        accuracy_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        loss_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
        StreamConfusionMatrix(num_classes=benchmark.n_classes, save_image=False),
        loggers=[interactive_logger, text_logger, tb_logger]
    )
    
    # CREATE THE STRATEGY INSTANCE (NAIVE)
    cl_strategy = Naive(
        model, SGD(model.parameters(), lr=0.001, momentum=0.9),
        CrossEntropyLoss(), train_mb_size=500, train_epochs=10, eval_mb_size=100,
        evaluator=eval_plugin)
    
    return benchmark, model, cl_strategy

def run_continual_learning_with_fisher_analysis():
    """
    Main function that runs the continual learning experiment with Fisher Information analysis
    """
    # Setup experiment
    benchmark, model, cl_strategy = setup_experiment()
    
    # Check if GPU is available and set device consistently
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Move model to device BEFORE training
    model = model.to(device)
    
    # Update the strategy's model reference to use the device-moved model
    cl_strategy.model = model
    
    # Initialize Fisher Information tracking
    fisher_history = {}
    experiences_data = []  # Store experience data for Fisher computation
    
    print('Starting experiment...')
    print("="*60)
    
    results = []
    
    # TRAINING LOOP
    for exp_idx, experience in enumerate(benchmark.train_stream):
        print(f"\n🔄 EXPERIENCE {exp_idx}")
        print(f"Current Classes: {experience.classes_in_this_experience}")
        print(f"Training samples: {len(experience.dataset)}")
        print(f"Model device: {next(model.parameters()).device}")
        
        # Store experience data for later Fisher computation
        experiences_data.append(experience)
        
        # Test data access before training
        print("🔍 Testing data access...")
        if not test_experience_data_access(experience):
            print("⚠️  Warning: Data access test failed, but continuing with training...")
        
        # Train the model on current experience
        print("Training...")
        try:
            res = cl_strategy.train(experience, num_workers=4)
            print('✅ Training completed')
        except Exception as e:
            print(f"❌ Training failed: {e}")
            print("Trying with num_workers=0...")
            try:
                res = cl_strategy.train(experience, num_workers=0)
                print('✅ Training completed with num_workers=0')
            except Exception as e2:
                print(f"❌ Training failed completely: {e2}")
                continue
        
        # Evaluate on test set
        print('Computing accuracy on the whole test set')
        try:
            test_results = cl_strategy.eval(benchmark.test_stream, num_workers=4)
            results.append(test_results)
        except Exception as e:
            print(f"Warning: Evaluation failed: {e}")
            try:
                test_results = cl_strategy.eval(benchmark.test_stream, num_workers=0)
                results.append(test_results)
            except Exception as e2:
                print(f"Evaluation failed completely: {e2}")
                results.append({})
        
        # 🧠 COMPUTE FISHER INFORMATION MATRIX
        print(f"🧠 Computing Fisher Information Matrix for Experience {exp_idx}...")
        print(f"   Model is on device: {next(model.parameters()).device}")
        print(f"   Will compute Fisher Information on device: {device}")
        
        try:
            # Extract subset of data for Fisher computation (to speed up computation)
            fisher_loader = extract_experience_data(experience, num_samples=500)
            
            # Compute Fisher Information with explicit device handling
            fisher_dict = compute_fisher_information_matrix(
                model=model, 
                data_loader=fisher_loader, 
                device=device,
                num_samples=500  # Limit samples for faster computation
            )
            
            # Store Fisher Information for this experience
            fisher_history[exp_idx] = fisher_dict
            
            # Print some statistics about Fisher Information
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            # Safely compute average Fisher Information (handle device)
            avg_fisher_values = []
            for fisher_values in fisher_dict.values():
                fisher_cpu = fisher_values.cpu() if fisher_values.is_cuda else fisher_values
                avg_fisher_values.append(fisher_cpu.mean().item())
            
            avg_fisher = np.mean(avg_fisher_values) if avg_fisher_values else 0.0
            
            print(f"📊 Fisher Info Stats for Experience {exp_idx}:")
            print(f"   Total parameters: {total_params:,}")
            print(f"   Average Fisher Information: {avg_fisher:.2e}")
            print(f"   Parameter groups analyzed: {len(fisher_dict)}")
            print(f"   Fisher Information stored on device: {list(fisher_dict.values())[0].device}")
            
        except Exception as e:
            print(f"❌ Fisher Information computation failed for experience {exp_idx}: {e}")
            print(f"Error details: {type(e).__name__}: {str(e)}")
            # Print additional debug info
            print(f"Model device: {next(model.parameters()).device}")
            print(f"Target device: {device}")
            # Continue with the next experience
        
        # Create intermediate visualization after each experience (if we have data)
        if len(fisher_history) >= 2:  # Need at least 2 experiences for meaningful analysis
            print("📈 Creating intermediate Fisher Information visualization...")
            try:
                visualize_fisher_information(
                    fisher_history, 
                    save_path=f'fisher_analysis_exp_{exp_idx}.png'
                )
            except Exception as e:
                print(f"Warning: Could not create visualization: {e}")
        
        print("-" * 50)
    
    # Check if we have any Fisher Information data
    if len(fisher_history) == 0:
        print("\n❌ No Fisher Information data was collected!")
        print("The training completed but Fisher Information analysis failed.")
        print("This might be due to device mismatch or dataset access issues.")
        
        # Save the model anyway
        torch.save(model.state_dict(), "final_splitmnist_model.pth")
        print("✅ Model saved as final_splitmnist_model.pth")
        
        return {}, results, None, None
    
    # 📊 COMPREHENSIVE FISHER INFORMATION ANALYSIS
    print("\n" + "="*60)
    print("🔬 COMPREHENSIVE FISHER INFORMATION ANALYSIS")
    print("="*60)
    
    try:
        # 1. Create comprehensive visualizations
        print("1️⃣ Creating comprehensive visualizations...")
        visualize_fisher_information(fisher_history, save_path='final_fisher_analysis.png')
        
        # 2. Analyze parameter sensitivity
        if len(fisher_history) > 1:
            print("\n2️⃣ Analyzing parameter sensitivity...")
            sensitivity_df, param_sensitivity = analyze_parameter_sensitivity(fisher_history)
            
            if len(param_sensitivity) > 0:
                print("📋 Parameter Sensitivity Summary:")
                print(param_sensitivity.head(10))
                
                # Save sensitivity analysis
                sensitivity_df.to_csv('parameter_sensitivity_analysis.csv', index=False)
                param_sensitivity.to_csv('parameter_sensitivity_summary.csv')
            else:
                print("No parameter sensitivity data available.")
            
            # 3. Detailed analysis of top parameters
            print("\n3️⃣ Creating detailed analysis for most important parameters...")
            top_params = create_detailed_parameter_analysis(fisher_history, top_n_params=8)
            
            if top_params:
                print("🏆 Top 5 Most Important Parameters (by average Fisher Information):")
                for i, (param_name, avg_importance) in enumerate(top_params[:5], 1):
                    print(f"   {i}. {param_name}: {avg_importance:.2e}")
            else:
                print("No top parameters data available.")
        else:
            print("\n⚠️  Only one experience has Fisher Information data.")
            print("Sensitivity analysis requires at least 2 experiences.")
            sensitivity_df, param_sensitivity, top_params = None, None, None
        
        # 4. Save Fisher Information history
        print("\n4️⃣ Saving Fisher Information data...")
        save_fisher_information(fisher_history, 'fisher_information_complete.pt')
        
        # 5. Generate summary report
        print("\n5️⃣ Generating summary report...")
        generate_fisher_summary_report(fisher_history, param_sensitivity, top_params)
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        print("But Fisher Information data was collected and saved.")
        try:
            save_fisher_information(fisher_history, 'fisher_information_complete.pt')
        except:
            pass
        sensitivity_df, param_sensitivity, top_params = None, None, None
    
    # Save the final trained model
    torch.save(model.state_dict(), "final_splitmnist_model.pth")
    print("\n✅ Model saved as final_splitmnist_model.pth")
    
    print("\n🎉 ANALYSIS COMPLETE!")
    print("Generated files:")
    if len(fisher_history) > 0:
        print("  📊 final_fisher_analysis.png - Comprehensive Fisher Information visualization")
        print("  📈 fisher_analysis_exp_*.png - Progressive analysis plots")
        print("  💾 fisher_information_complete.pt - Complete Fisher Information data")
        if sensitivity_df is not None and len(sensitivity_df) > 0:
            print("  📋 parameter_sensitivity_analysis.csv - Detailed sensitivity data")
            print("  📊 parameter_sensitivity_summary.csv - Summary statistics")
        print("  📄 fisher_summary_report.txt - Human-readable summary")
    
    return fisher_history, results, param_sensitivity, top_params

def generate_fisher_summary_report(fisher_history, param_sensitivity, top_params):
    """Generate a human-readable summary report"""
    
    if len(fisher_history) == 0:
        print("No Fisher Information data to generate report from.")
        return
    
    experiences = sorted(fisher_history.keys())
    
    report = []
    report.append("=" * 80)
    report.append("FISHER INFORMATION MATRIX ANALYSIS REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Overview
    report.append("📋 OVERVIEW")
    report.append("-" * 20)
    report.append(f"Number of experiences analyzed: {len(experiences)}")
    report.append(f"Total parameters tracked: {len(list(fisher_history[list(fisher_history.keys())[0]].keys()))}")
    report.append("")
    
    # Parameter importance evolution
    report.append("📈 PARAMETER IMPORTANCE EVOLUTION")
    report.append("-" * 40)
    
    for exp in experiences:
        fisher_dict = fisher_history[exp]
        
        # Safely compute statistics with device handling
        avg_values = []
        max_values = []
        for fisher_values in fisher_dict.values():
            fisher_cpu = fisher_values.cpu() if fisher_values.is_cuda else fisher_values
            avg_values.append(fisher_cpu.mean().item())
            max_values.append(fisher_cpu.max().item())
        
        avg_importance = np.mean(avg_values) if avg_values else 0.0
        max_importance = max(max_values) if max_values else 0.0
        
        report.append(f"Experience {exp}:")
        report.append(f"  Average Fisher Information: {avg_importance:.2e}")
        report.append(f"  Maximum Fisher Information: {max_importance:.2e}")
    
    report.append("")
    
    # Most important parameters
    if top_params is not None and len(top_params) > 0:
        report.append("🏆 TOP 10 MOST IMPORTANT PARAMETERS")
        report.append("-" * 45)
        
        for i, (param_name, avg_importance) in enumerate(top_params[:10], 1):
            report.append(f"{i:2d}. {param_name[:50]:<50} | Avg Fisher: {avg_importance:.2e}")
        
        report.append("")
    
    # Most sensitive parameters
    if param_sensitivity is not None and len(param_sensitivity) > 0:
        report.append("🔄 TOP 10 MOST SENSITIVE PARAMETERS")
        report.append("-" * 42)
        
        top_sensitive = param_sensitivity.head(10)
        for i, (param_name, row) in enumerate(top_sensitive.iterrows(), 1):
            volatility = row['volatility']
            mean_change = row['mean']
            report.append(f"{i:2d}. {param_name[:40]:<40} | Volatility: {volatility:.2e} | Avg Change: {mean_change:.2e}")
        
        report.append("")
    
    # Key insights
    report.append("💡 KEY INSIGHTS")
    report.append("-" * 20)
    
    # Calculate some interesting statistics
    all_importance_values = []
    for exp in experiences:
        for fisher_values in fisher_history[exp].values():
            fisher_cpu = fisher_values.cpu() if fisher_values.is_cuda else fisher_values
            all_importance_values.extend(fisher_cpu.flatten().tolist())
    
    if all_importance_values:
        overall_mean = np.mean(all_importance_values)
        overall_std = np.std(all_importance_values)
        
        report.append(f"• Overall Fisher Information mean: {overall_mean:.2e}")
        report.append(f"• Overall Fisher Information std: {overall_std:.2e}")
    
    if param_sensitivity is not None and len(param_sensitivity) > 0:
        report.append(f"• Most volatile parameter: {param_sensitivity.index[0]}")
        report.append(f"• Most stable parameter: {param_sensitivity.index[-1]}")
    
    # Experience-to-experience changes
    if len(experiences) > 1:
        max_change_exp = None
        max_change_value = 0
        
        for i in range(1, len(experiences)):
            prev_exp = experiences[i-1]
            curr_exp = experiences[i]
            
            # Safely compute averages
            prev_values = []
            curr_values = []
            for fisher_values in fisher_history[prev_exp].values():
                fisher_cpu = fisher_values.cpu() if fisher_values.is_cuda else fisher_values
                prev_values.append(fisher_cpu.mean().item())
            for fisher_values in fisher_history[curr_exp].values():
                fisher_cpu = fisher_values.cpu() if fisher_values.is_cuda else fisher_values
                curr_values.append(fisher_cpu.mean().item())
            
            prev_avg = np.mean(prev_values) if prev_values else 0
            curr_avg = np.mean(curr_values) if curr_values else 0
            
            change = abs(curr_avg - prev_avg) / prev_avg if prev_avg > 0 else 0
            
            if change > max_change_value:
                max_change_value = change
                max_change_exp = f"{prev_exp} -> {curr_exp}"
        
        if max_change_exp:
            report.append(f"• Largest parameter importance change: {max_change_exp} ({max_change_value:.1%})")
    
    report.append("")
    report.append("=" * 80)
    
    # Write report to file
    try:
        with open('fisher_summary_report.txt', 'w') as f:
            f.write('\n'.join(report))
        print("📄 Summary report saved to fisher_summary_report.txt")
    except Exception as e:
        print(f"Could not save summary report: {e}")
    
    # Also print to console
    print('\n'.join(report))

if __name__ == "__main__":
    try:
        # Run the complete analysis
        fisher_history, results, param_sensitivity, top_params = run_continual_learning_with_fisher_analysis()
        
        print("\n🔍 For detailed analysis, check the generated files:")
        if len(fisher_history) > 0:
            print("  - fisher_summary_report.txt: Human-readable summary")
            print("  - final_fisher_analysis.png: Comprehensive visualizations")
            if param_sensitivity is not None and len(param_sensitivity) > 0:
                print("  - parameter_sensitivity_analysis.csv: Raw sensitivity data")
        
        print("\n✅ Experiment completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Experiment failed with error: {e}")
        print("Check the error details above for debugging information.")
        
        # Still try to save any available data
        try:
            # If model exists in global scope, save it
            if 'model' in locals() or 'model' in globals():
                torch.save(model.state_dict(), "final_splitmnist_model_partial.pth")
                print("Partial model saved as final_splitmnist_model_partial.pth")
        except:
            pass