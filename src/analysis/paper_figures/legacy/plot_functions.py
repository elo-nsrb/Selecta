"""
Module: plot_functions.py
Purpose: Load active learning results and generate visualization plots
for comparing different machine learning strategies across multiple diseases.

Key Functions:
- load_all_training_data(): Simple loader for training metrics from a single sampling strategy
- load_training_data(): Advanced loader supporting multiple data sources (save_dir, propensity_score)
- plot_active_learning_curves_without_fitting(): Main visualization function for learning curves
"""

import pandas as pd
import numpy as np
import os
import colorcet as cc
from scipy.optimize import curve_fit
from scipy.optimize import fsolve
import seaborn as sns
import matplotlib.pyplot as plt
import glob
from statannotations.Annotator import Annotator
from .style import *


# ============================================================================
# CURVE FITTING FUNCTIONS
# ============================================================================



def save_svg_pdf_png(svg_path, **kw):
    """Save the current figure as SVG (svg_path) and as PDF and PNG next to it."""
    plt.savefig(svg_path, **kw)
    base = os.path.splitext(svg_path)[0]
    plt.savefig(base + ".pdf", **kw)
    plt.savefig(base + ".png", **kw)

def get_smooth(df_avg, metr, span=10):
    """
    Apply exponential weighted moving average smoothing to metric data.
    
    Args:
        df_avg (pd.DataFrame): Input dataframe with metric column
        metr (str): Column name of metric to smooth
        span (int): Span for exponential weighted moving average (default: 10)
    
    Returns:
        pd.DataFrame: DataFrame with added 'smoothed' column containing smoothed values
    
    Note:
        - Uses backward fill, then forward fill to handle NaN values
    """
    df_avg["smoothed"] = df_avg[metr].ewm(span=span, adjust=False).mean()
    df_avg["smoothed"] = df_avg["smoothed"].bfill()  # Fill from end backwards
    df_avg["smoothed"] = df_avg["smoothed"].ffill()  # Fill from start forwards
    return df_avg


# ============================================================================
# MAIN VISUALIZATION FUNCTION
# ============================================================================

def plot_active_learning_curves_without_fitting(
                    all_,
                    x,
                    metr,
                    methods,
                    palette,
                    outdir,
                    smooth=True,
                    savename="learning_curves",
                    top_max=20,
                    window_size=20,
                    max_number_samples=None,
                    size=(5,5), 
                    figsize=(20,15),
                    xlim=500,
                    ylim=None,
                    axis_toremove=[],
                    models=[],
                    model_styles={"MLP": "-", "XGBoost": ":"},
                    xlabel="Training set size",
                    ylabel="Multimodal AULC",
                    all_balanced_training=None,
                    all_unbalanced_training=None,
                    alpha=0.1
                ):
    """
    Generate learning curve plots comparing different active learning strategies across diseases.
    
    This function creates a subplot grid (one per disease) showing how model performance
    improves with increasing training set size for different AL strategies.
    
    Args:
        all_ (pd.DataFrame): Main metrics dataframe with columns: method, Disease, x, metr, ml_model
        x (str): Column name for x-axis (typically 'Training set size')
        metr (str): Column name for y-axis metric (typically 'AULC')
        methods (list): List of method names to include in plots
        palette (dict): Color mapping for methods
        outdir (str): Output directory for saving plots
        smooth (bool): Whether to apply exponential smoothing (default: True)
        savename (str): Base name for saved figure
        top_max (int): Number of top values to average for maximum calculation
        window_size (int): Span for exponential weighted moving average
        max_number_samples (int): Maximum x-value to display (optional)
        size (tuple): Subplot grid dimensions (rows, cols)
        figsize (tuple): Figure size (width, height)
        xlim (int): Maximum x-axis limit
        ylim (int): Maximum y-axis limit
        axis_toremove (list): Indices of subplots to remove (for incomplete grids)
        models (list): ML models to plot; if empty, defaults to ["MLP"]
        model_styles (dict): Line styles for different models
        xlabel (str): X-axis label
        ylabel (str): Y-axis label
        all_balanced_training (pd.DataFrame): Reference metrics for all balanced training data
        all_unbalanced_training (pd.DataFrame): Reference metrics for all unbalanced training data
        alpha (float): Transparency for plots (currently unused)
    
    Returns:
        pd.DataFrame: Aggregated metrics with columns: method, Disease, ml_model, maximum,
                      All balanced training set, 99% of all balanced training set
    
    Process:
        1. Create subplot grid for each disease
        2. For each disease, filter data for specified methods
        3. Group by method and ML model, then smooth the metric
        4. Plot smoothed curves with optional reference lines
        5. Save figure and return aggregated statistics
    """
    sns.set(style="white", font_scale=2)
    fig, axes = plt.subplots(size[0], size[1], figsize=(20, 15))
    axes = axes.flatten()

    method_name = "|".join(methods)  # Create regex pattern to match any method
    df_avg_tot = []  # Accumulate aggregated metrics
    
    for i, disease in enumerate(all_.Disease.unique()):
        print(disease)
        ax = axes[i]
        
        # Filter data for this disease and specified methods
        to_plot = all_[all_["method"].str.contains("%s" % (method_name))
                       & (all_["Disease"] == disease)]
        
        # Optionally limit x-axis range
        if max_number_samples is not None:
            to_plot = to_plot[to_plot[x] <= max_number_samples]
        
        # Add reference line: performance with all balanced training data
        if all_balanced_training is not None:
            toplot_all = all_balanced_training[(all_balanced_training["Disease"] == disease)]
            all_p = toplot_all.groupby([x])[metr].mean().values[0]
            ax.axhline(all_p, linestyle="-.", label="All training data (Balanced)", c="k")
        
        # Add reference line: performance with all unbalanced training data
        if all_unbalanced_training is not None:    
            toplot_all_all = all_unbalanced_training[(all_unbalanced_training["Disease"]==disease)]
            all_ppp = toplot_all_all.groupby([x])[metr].mean().values[0] #.reset_index()
            ax.axhline(all_ppp, linestyle =":", label="All training data (Unbalanced)",c="k")
            
        if not smooth:
                sns.lineplot(data=to_plot, x=x, y=metr, hue="method", ax=ax, 
                             palette=palette,#alpha=alpha, 
                             errorbar=None)
        if len(models) == 0:
            models = ["MLP"]
            to_plot["ml_model"] = "MLP"
        
        # Plot each method and ML model combination
        for mod in to_plot["ml_model"].unique():
            for met in methods:
                # Aggregate metrics by grouping
                df_a = to_plot[(to_plot.method == "%s" % (met)) & (to_plot["ml_model"] == mod)]\
                       .groupby(["method", x])[metr].mean().reset_index()
                
                if len(df_a) > 0:
                    # Smooth the aggregated curve
                    df_a = get_smooth(df_a, metr, window_size)
                    df_a["Disease"] = disease
                    df_a["method"] = met
                    df_a["ml_model"] = mod
                    
                    # Plot smoothed curve
                    if smooth:
                        sns.lineplot(x=x, y="smoothed", data=df_a, hue="method", ax=ax, 
                                    palette=palette, errorbar=None)
                    
                    # Calculate maximum performance (average of top values)
                    max_ = df_a["smoothed"].sort_values(ascending=False)[:top_max].mean()
                    df_a["maximum"] = max_
                    
                    df_avg_tot.append(df_a)
        
        # Set axis properties
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        
        # Legend only on last subplot
        if i < len(axes) - 1:
            ax.legend().remove()
        else:
            ax.legend(bbox_to_anchor=(1, 1))
        
        ax.set_title(disease)
        
        # Set axis limits
        if xlim is not None:
            ax.set_xlim(0, min(xlim, xmax))
        if ylim is not None:
            ax.set_ylim(0, min(ylim, ymax))
    
    # Remove unused subplots from incomplete grids
    for ii in axis_toremove:
        axes[ii].remove()
        axes[ii].set_xticks([])
        axes[ii].set_yticks([])
        axes[ii].set_frame_on(False)
        axes[ii].set_xticklabels([])
        axes[ii].set_yticklabels([])
    
    # Save figure
    plt.subplots_adjust(wspace=0.4)
    save_svg_pdf_png(os.path.join(outdir, savename + ".svg"))
    plt.show()
    
    # Add reference lines to aggregated metrics
    df_avg_tot = pd.concat(df_avg_tot)
    if all_balanced_training is not None:
        df_avg_tot["All balanced training set"] = all_p
        df_avg_tot["99% of all balanced training set"] = all_p * 0.99
    
    return df_avg_tot
