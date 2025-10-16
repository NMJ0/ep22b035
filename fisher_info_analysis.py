# Fixed Fisher Information Analysis with Proper Device Handling
# This version ensures all tensors are on the correct device

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

def compute_fisher_information_matrix(model, data_loader, device='cpu', num_samples=None):
    """
    Compute the Fisher Information Matrix for a given model and dataset.
    
    Args:
        model: PyTorch model
        data_loader: DataLoader for the dataset
        device: Device to run computations on
        num_samples: Maximum number of samples to use (None for all)
    
    Returns:
        fisher_dict: Dictionary containing Fisher Information for each parameter
    """
    # Ensure model is on the correct device
    model = model.to(device)
    model.eval()
    
    fisher_dict = {}
    
    # Initialize Fisher Information matrix on the correct device
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher_dict[name] = torch.zeros_like(param.data).to(device)
    
    total_samples = 0
    
    print(f"Computing Fisher Information Matrix on device: {device}")
    
    for batch_idx, batch in enumerate(data_loader):
        if num_samples is not None and total_samples >= num_samples:
            break
        
        # Handle different batch formats from Avalanche
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            data, target = batch[0], batch[1]
        else:
            # Fallback for unexpected formats
            print(f"Unexpected batch format: {type(batch)}")
            continue
        
        # Ensure data and target are on the correct device
        data = data.to(device)
        target = target.to(device)
        batch_size = data.size(0)
        
        # Process each sample in the batch
        samples_to_process = min(batch_size, num_samples - total_samples if num_samples else batch_size)
        
        for i in range(samples_to_process):
            # Zero gradients
            model.zero_grad()
            
            # Get the prediction for this sample
            sample_data = data[i:i+1]
            sample_target = target[i:i+1]
            
            # Forward pass
            output = model(sample_data)
            
            # Compute negative log-likelihood
            loss = F.cross_entropy(output, sample_target)
            
            # Backward pass
            loss.backward()
            
            # Accumulate squared gradients (Fisher Information)
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    # Ensure gradient is on the same device as Fisher Information matrix
                    grad_on_device = param.grad.data.to(device)
                    fisher_dict[name] += grad_on_device ** 2
            
            total_samples += 1
            
            if total_samples % 100 == 0:
                print(f"Processed {total_samples} samples...")
    
    # Average over all samples and ensure everything stays on the correct device
    for name in fisher_dict:
        fisher_dict[name] = (fisher_dict[name] / total_samples).to(device)
    
    print(f"Fisher Information Matrix computed for {total_samples} samples on device: {device}")
    return fisher_dict

def extract_experience_data(experience, num_samples=1000):
    """
    Extract a subset of data from an Avalanche experience for Fisher Information computation.
    
    Args:
        experience: Avalanche experience object
        num_samples: Number of samples to extract
    
    Returns:
        DataLoader: DataLoader containing the extracted samples
    """
    print(f"Extracting data from experience with {len(experience.dataset)} total samples...")
    
    # Create a simple DataLoader directly from the experience dataset
    # Avalanche datasets can be used directly with DataLoader
    
    # Limit the number of samples if requested
    if num_samples is not None and num_samples < len(experience.dataset):
        # Create indices for sampling
        indices = torch.randperm(len(experience.dataset))[:num_samples]
        
        # Create a subset
        from torch.utils.data import Subset
        subset_dataset = Subset(experience.dataset, indices.tolist())
        
        # Create DataLoader from subset
        fisher_loader = DataLoader(subset_dataset, batch_size=32, shuffle=False, 
                                 num_workers=0)  # Set num_workers=0 to avoid multiprocessing issues
    else:
        # Use the full dataset
        fisher_loader = DataLoader(experience.dataset, batch_size=32, shuffle=False, 
                                 num_workers=0)
    
    print(f"Created DataLoader with {len(fisher_loader.dataset)} samples")
    return fisher_loader

def visualize_fisher_information(fisher_history, save_path=None):
    """
    Create comprehensive visualizations of Fisher Information across experiences.
    
    Args:
        fisher_history: Dictionary with experience numbers as keys and fisher_dict as values
        save_path: Path to save the visualization
    """
    
    # Extract parameter importance across experiences
    param_importance = defaultdict(list)
    experiences = sorted(fisher_history.keys())
    
    for exp in experiences:
        fisher_dict = fisher_history[exp]
        for param_name, fisher_values in fisher_dict.items():
            # Ensure tensor is on CPU for numpy conversion
            fisher_cpu = fisher_values.cpu() if fisher_values.is_cuda else fisher_values
            # Use mean of Fisher Information as importance measure
            importance = fisher_cpu.mean().item()
            param_importance[param_name].append(importance)
    
    # Create DataFrame for easier plotting
    df_data = []
    for param_name, importances in param_importance.items():
        for exp, importance in zip(experiences, importances):
            df_data.append({
                'Parameter': param_name,
                'Experience': exp,
                'Fisher_Information': importance
            })
    
    df = pd.DataFrame(df_data)
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # 1. Heatmap of parameter importance across experiences
    pivot_df = df.pivot(index='Parameter', columns='Experience', values='Fisher_Information')
    sns.heatmap(pivot_df, annot=True, cmap='viridis', ax=axes[0,0], fmt='.2e', cbar_kws={'label': 'Fisher Information'})
    axes[0,0].set_title('Fisher Information Matrix Across Experiences', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel('Experience', fontsize=12)
    axes[0,0].set_ylabel('Parameters', fontsize=12)
    
    # 2. Line plot showing evolution of parameter importance
    colors = plt.cm.tab10(np.linspace(0, 1, len(pivot_df.index)))
    for i, param in enumerate(pivot_df.index):
        axes[0,1].plot(pivot_df.columns, pivot_df.loc[param], marker='o', 
                      label=param[:20] + '...' if len(param) > 20 else param, 
                      color=colors[i], linewidth=2, markersize=6)
    axes[0,1].set_title('Parameter Importance Evolution', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Experience', fontsize=12)
    axes[0,1].set_ylabel('Fisher Information (log scale)', fontsize=12)
    axes[0,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    axes[0,1].set_yscale('log')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Bar plot of average importance per parameter
    avg_importance = pivot_df.mean(axis=1).sort_values(ascending=True)
    bars = avg_importance.plot(kind='barh', ax=axes[1,0], color='skyblue', edgecolor='navy')
    axes[1,0].set_title('Average Parameter Importance Across All Experiences', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('Average Fisher Information', fontsize=12)
    axes[1,0].grid(True, alpha=0.3, axis='x')
    
    # 4. Relative change heatmap
    # Compute relative changes between consecutive experiences
    relative_changes = pivot_df.copy()
    for i in range(1, len(pivot_df.columns)):
        prev_col = pivot_df.columns[i-1]
        curr_col = pivot_df.columns[i]
        relative_changes[curr_col] = ((pivot_df[curr_col] - pivot_df[prev_col]) / 
                                     (pivot_df[prev_col] + 1e-8)) * 100  # Percentage change
    
    # Remove the first column as it has no previous experience to compare with
    if len(pivot_df.columns) > 1:
        relative_changes = relative_changes.iloc[:, 1:]
        
        sns.heatmap(relative_changes, annot=True, cmap='RdBu_r', center=0, ax=axes[1,1], 
                    fmt='.1f', cbar_kws={'label': 'Relative Change (%)'})
        axes[1,1].set_title('Relative Change in Fisher Information Between Experiences', fontsize=14, fontweight='bold')
        axes[1,1].set_xlabel('Experience Transition', fontsize=12)
        axes[1,1].set_ylabel('Parameters', fontsize=12)
    else:
        axes[1,1].text(0.5, 0.5, 'Need multiple experiences\nfor relative change analysis', 
                      ha='center', va='center', transform=axes[1,1].transAxes, fontsize=12)
        axes[1,1].set_title('Relative Change Analysis', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    plt.show()
    return fig

def analyze_parameter_sensitivity(fisher_history):
    """
    Analyze which parameters are most sensitive to new experiences.
    """
    experiences = sorted(fisher_history.keys())
    sensitivity_data = []
    
    for i, exp in enumerate(experiences[1:], 1):  # Start from second experience
        prev_exp = experiences[i-1]
        curr_fisher = fisher_history[exp]
        prev_fisher = fisher_history[prev_exp]
        
        for param_name in curr_fisher:
            # Ensure tensors are on CPU for computation
            curr_fisher_cpu = curr_fisher[param_name].cpu() if curr_fisher[param_name].is_cuda else curr_fisher[param_name]
            prev_fisher_cpu = prev_fisher[param_name].cpu() if prev_fisher[param_name].is_cuda else prev_fisher[param_name]
            
            curr_importance = curr_fisher_cpu.mean().item()
            prev_importance = prev_fisher_cpu.mean().item()
            
            # Calculate relative change
            if prev_importance > 1e-10:  # Avoid division by very small numbers
                relative_change = (curr_importance - prev_importance) / prev_importance
            else:
                relative_change = 0
            
            sensitivity_data.append({
                'Parameter': param_name,
                'Experience_Transition': f'{prev_exp}->{exp}',
                'Relative_Change': relative_change,
                'Current_Importance': curr_importance,
                'Previous_Importance': prev_importance,
                'Absolute_Change': curr_importance - prev_importance
            })
    
    sensitivity_df = pd.DataFrame(sensitivity_data)
    
    # Find most sensitive parameters
    if len(sensitivity_data) > 0:
        param_sensitivity = sensitivity_df.groupby('Parameter')['Relative_Change'].agg(['mean', 'std', 'max', 'min'])
        param_sensitivity['volatility'] = param_sensitivity['std']
        param_sensitivity = param_sensitivity.sort_values('volatility', ascending=False)
        
        print("Top 5 Most Sensitive Parameters (by volatility):")
        print(param_sensitivity.head())
    else:
        param_sensitivity = pd.DataFrame()
        print("No sensitivity data available.")
    
    return sensitivity_df, param_sensitivity

def create_detailed_parameter_analysis(fisher_history, top_n_params=5):
    """
    Create detailed analysis and visualization for top N most important parameters.
    """
    # Calculate average importance for each parameter
    param_avg_importance = {}
    experiences = sorted(fisher_history.keys())
    
    for exp in experiences:
        fisher_dict = fisher_history[exp]
        for param_name, fisher_values in fisher_dict.items():
            if param_name not in param_avg_importance:
                param_avg_importance[param_name] = []
            # Ensure tensor is on CPU for computation
            fisher_cpu = fisher_values.cpu() if fisher_values.is_cuda else fisher_values
            param_avg_importance[param_name].append(fisher_cpu.mean().item())
    
    # Find top N parameters by average importance
    avg_importances = {param: np.mean(values) for param, values in param_avg_importance.items()}
    top_params = sorted(avg_importances.items(), key=lambda x: x[1], reverse=True)[:top_n_params]
    
    # Create detailed plot for top parameters
    fig, axes = plt.subplots(2, 1, figsize=(15, 12))
    
    # Plot 1: Detailed evolution of top parameters
    for param_name, _ in top_params:
        values = param_avg_importance[param_name]
        axes[0].plot(experiences, values, marker='o', linewidth=3, markersize=8, 
                    label=param_name[:30] + '...' if len(param_name) > 30 else param_name)
    
    axes[0].set_title(f'Evolution of Top {top_n_params} Most Important Parameters', fontsize=16, fontweight='bold')
    axes[0].set_xlabel('Experience', fontsize=14)
    axes[0].set_ylabel('Fisher Information', fontsize=14)
    axes[0].legend(fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')
    
    # Plot 2: Heatmap of top parameters only
    top_param_names = [param[0] for param in top_params]
    filtered_data = []
    
    for exp in experiences:
        fisher_dict = fisher_history[exp]
        for param_name in top_param_names:
            if param_name in fisher_dict:
                # Ensure tensor is on CPU for computation
                fisher_cpu = fisher_dict[param_name].cpu() if fisher_dict[param_name].is_cuda else fisher_dict[param_name]
                importance = fisher_cpu.mean().item()
                filtered_data.append({
                    'Parameter': param_name[:30] + '...' if len(param_name) > 30 else param_name,
                    'Experience': exp,
                    'Fisher_Information': importance
                })
    
    if filtered_data:
        filtered_df = pd.DataFrame(filtered_data)
        pivot_filtered = filtered_df.pivot(index='Parameter', columns='Experience', values='Fisher_Information')
        
        sns.heatmap(pivot_filtered, annot=True, cmap='plasma', ax=axes[1], fmt='.2e',
                    cbar_kws={'label': 'Fisher Information'})
        axes[1].set_title(f'Detailed View: Top {top_n_params} Parameters', fontsize=16, fontweight='bold')
        axes[1].set_xlabel('Experience', fontsize=14)
        axes[1].set_ylabel('Parameters', fontsize=14)
    else:
        axes[1].text(0.5, 0.5, 'No parameter data available', ha='center', va='center', 
                    transform=axes[1].transAxes, fontsize=12)
    
    plt.tight_layout()
    plt.show()
    
    return top_params

def save_fisher_information(fisher_history, filename='fisher_information_history.pt'):
    """
    Save Fisher Information history to a file.
    """
    # Move all tensors to CPU before saving to ensure compatibility
    fisher_history_cpu = {}
    for exp, fisher_dict in fisher_history.items():
        fisher_history_cpu[exp] = {}
        for param_name, fisher_values in fisher_dict.items():
            fisher_history_cpu[exp][param_name] = fisher_values.cpu()
    
    torch.save(fisher_history_cpu, filename)
    print(f"Fisher Information history saved to {filename}")

def load_fisher_information(filename='fisher_information_history.pt'):
    """
    Load Fisher Information history from a file.
    """
    fisher_history = torch.load(filename, map_location='cpu')  # Load to CPU first
    print(f"Fisher Information history loaded from {filename}")
    return fisher_history

# Simple test function to verify dataset access
def test_experience_data_access(experience):
    """
    Test function to verify we can properly access data from an Avalanche experience.
    """
    print(f"Testing data access for experience...")
    print(f"Dataset type: {type(experience.dataset)}")
    print(f"Dataset length: {len(experience.dataset)}")
    
    try:
        # Try to create a simple DataLoader
        test_loader = DataLoader(experience.dataset, batch_size=4, shuffle=False, num_workers=0)
        
        # Try to get one batch
        for batch_idx, batch in enumerate(test_loader):
            print(f"Successfully loaded batch {batch_idx}")
            print(f"Batch type: {type(batch)}")
            
            if isinstance(batch, (list, tuple)):
                print(f"Batch length: {len(batch)}")
                if len(batch) >= 2:
                    data, target = batch[0], batch[1]
                    print(f"Data shape: {data.shape}")
                    print(f"Target shape: {target.shape}")
                    print(f"Data device: {data.device}")
                    print(f"Target device: {target.device}")
                    print("✅ Data access test passed!")
                    return True
            break
    except Exception as e:
        print(f"❌ Data access test failed: {e}")
        return False
    
    return True

# Example usage function
def analyze_continual_learning_model(model, experiences, device='cpu', samples_per_exp=1000):
    """
    Complete analysis pipeline for continual learning model.
    
    Args:
        model: Trained PyTorch model
        experiences: List of Avalanche experiences
        device: Device to run computations on
        samples_per_exp: Number of samples to use per experience for Fisher computation
    
    Returns:
        fisher_history: Dictionary containing Fisher Information for each experience
    """
    fisher_history = {}
    
    print("Starting Fisher Information Analysis...")
    print("="*50)
    
    # Ensure model is on the correct device
    model = model.to(device)
    
    for i, experience in enumerate(experiences):
        print(f"\nAnalyzing Experience {i}:")
        print(f"Classes: {experience.classes_in_this_experience}")
        
        # Test data access first
        if not test_experience_data_access(experience):
            print(f"⚠️  Warning: Could not access data for experience {i}, skipping...")
            continue
        
        try:
            # Extract data for Fisher computation
            fisher_loader = extract_experience_data(experience, samples_per_exp)
            
            # Compute Fisher Information Matrix
            fisher_dict = compute_fisher_information_matrix(model, fisher_loader, device)
            fisher_history[i] = fisher_dict
            
            print(f"Fisher Information computed for Experience {i}")
        except Exception as e:
            print(f"❌ Fisher Information computation failed for experience {i}: {e}")
            continue
    
    print("\n" + "="*50)
    print("Analysis Complete!")
    
    if len(fisher_history) == 0:
        print("❌ No Fisher Information computed. Check your data access.")
        return fisher_history
    
    try:
        # Create visualizations
        print("Creating visualizations...")
        visualize_fisher_information(fisher_history, save_path='fisher_analysis.png')
        
        # Perform sensitivity analysis
        if len(fisher_history) > 1:
            print("Performing sensitivity analysis...")
            sensitivity_df, param_sensitivity = analyze_parameter_sensitivity(fisher_history)
            
            # Create detailed analysis for top parameters
            print("Creating detailed parameter analysis...")
            top_params = create_detailed_parameter_analysis(fisher_history)
            
            # Save results
            save_fisher_information(fisher_history)
            
            return fisher_history, sensitivity_df, param_sensitivity, top_params
        else:
            save_fisher_information(fisher_history)
            return fisher_history
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        save_fisher_information(fisher_history)
        return fisher_history