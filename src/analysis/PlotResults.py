import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
from statannotations.Annotator import Annotator
from utils import *
from plot_functions import *
import statsmodels.stats.multitest
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
from scipy.stats import wilcoxon, ttest_1samp
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import wilcoxon, ttest_rel
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import wilcoxon, ttest_rel
import matplotlib.patches as mpatches
from scipy import interpolate
# Map model names to dataset keys
model_dataset_map = {
    "MLP": 'mlp',
    "XGBoost": 'xgboost',
    "ElasticNet": 'en'
}
model_dataset_map_rev = {
   'mlp': "MLP",
    'xgboost':"XGBoost",
    "en":"ElasticNet"
}
# Define colors and markers for models
model_color = {
    "mlp": "#475b63", #PALETTE["SELECTA"],
    "xgboost": "#729b79",# PALETTE["SELECTA"],
    "en":"#6c6753",#  PALETTE["SELECTA"]
}
markers = {"MLP": "o", "XGBoost": "x", "ElasticNet": "s"}
offset = {"MLP": 0, "XGBoost": -0.2, "ElasticNet": +0.2}  # Adjusted offset values

# Cohort-size reduction: a learning curve whose isotonic fit has fewer distinct
# levels than this is treated as flat (no learning) and excluded.
MIN_ISOTONIC_LEVELS = 3


def isotonic_inverse(perf, sizes):
    """Monotone performance -> cohort-size map used for the cohort-reduction
    inversion. Returns the interpolator and the number of distinct fitted levels."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    fitted = iso.fit_transform(perf, sizes)
    return interpolate.interp1d(perf, fitted, fill_value="extrapolate"), np.unique(fitted).size


def trim_to_rounds_in_all_folds(df, methods=("SELECTA", "Uniform"), max_n=500):
    """Per disease, drop cohort sizes beyond the largest size reached by every fold
    of both reference methods, so the end of each fold-averaged curve is not an
    average over a subset of folds. Expects display method names (after
    method_mapping / legacy renames)."""
    if df is None or df.empty:
        return df
    kept = []
    for disease, d in df.groupby("Disease"):
        ref = d[d["method"].isin(methods)]
        cap = ref.groupby(["fold", "method"])["Number of samples"].max().min() if not ref.empty else max_n
        kept.append(d[d["Number of samples"] <= min(max_n, cap)])
    return pd.concat(kept)


def style_axis_open(ax, minor_x_grid=True):
    """Shared visual style for the pan-disease / cohort-reduction figures:
    open axes (no top/right box), a light hairline grid instead of the
    default heavy one. Purely cosmetic -- never touches data, limits, or
    statistics; safe to apply to any already-working plot."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c3c2b7")
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(direction="out", colors="#3a3a3a")
    ax.grid(False)
    ax.grid(visible=True, axis="both", color="#e1e0d9", linewidth=0.6, zorder=0)
    if minor_x_grid:
        ax.minorticks_on()
        ax.grid(visible=True, which="minor", axis="x", color="#eeeeea", linestyle="--", linewidth=0.4, zorder=0)
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(4))
        ax.tick_params(which="minor", left=False)
    ax.set_axisbelow(True)
    # Define method groups
method_groups = {
        'standard': ["SELECTA", "Uniform", "PSM-Uniform", "Entropy",
                   "PSM-SELECTA", "Coreset", "Badge"],
        'other_methods': ["SELECTA", "Uniform"],
        # 'en_methods': ["SELECTA", "uniform"],  # Common methods for ElasticNet
        'asymmetric': ["SELECTA","Uniform", "SELECTA-Uniform", "Uniform-SELECTA"]
    }
    # Define markers for different ML models
metrics_config = {
        'AUROC': {
            'ylabel': 'AUROC',
            'max_samples': {'mlp': 500, 'xgboost': 500, 'en': 500}
        },
        'normalized-AUPRC': {
            'ylabel': 'Normalized-AUPRC',
            'max_samples': {'mlp': 500, 'xgboost': 500, 'en': 500}
        }
    }
def set_publication_font(font_name='Arial', base_size=12):
    """
    Set publication-quality font and chart-chrome settings for all matplotlib
    and seaborn plots.

    Changed 2026-08-25: the previous call at the bottom of
    this file requested 'Quicksand', which is not installed in the environment
    these notebooks actually run in -- matplotlib was silently falling back to
    DejaVu Sans for every figure in the paper, regardless of this setting. The
    fallback stack below is now explicit and honest about what will actually
    render, and a few other rcParams (spines, grid, ticks, legend) are tightened
    for a cleaner, more "journal figure" look -- categorical colors (PALETTE in
    utils.py) are untouched.

    Parameters:
    -----------
    font_name : str
        Preferred font family. Falls back through a stack of fonts that are
        actually installed almost everywhere; DejaVu Sans is the guaranteed floor.
    base_size : int
        Base font size for the plots.
    """
    # Explicit, honest fallback stack -- 'font_name' is tried first, then a set
    # of common publication sans faces, then the guaranteed-available floor.
    sans_stack = [font_name, 'Helvetica Neue', 'Helvetica', 'Arial', 'Nimbus Sans',
                  'Liberation Sans', 'DejaVu Sans', 'sans-serif']
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = sans_stack

    # Type scale -- a clear, restrained hierarchy rather than one flat size
    plt.rcParams['font.size'] = base_size
    plt.rcParams['axes.titlesize'] = base_size + 1
    plt.rcParams['axes.titleweight'] = 'semibold'
    plt.rcParams['axes.labelsize'] = base_size
    plt.rcParams['axes.labelweight'] = 'regular'
    plt.rcParams['xtick.labelsize'] = base_size - 1
    plt.rcParams['ytick.labelsize'] = base_size - 1
    plt.rcParams['legend.fontsize'] = base_size - 1
    plt.rcParams['legend.title_fontsize'] = base_size

    # Axes/spines -- open axes (top+right spines off) instead of a full box,
    # a thinner, more neutral spine weight than pure black
    plt.rcParams['axes.linewidth'] = 0.9
    plt.rcParams['axes.edgecolor'] = '#333333'
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False

    # Grid -- light, horizontal-only reference lines instead of a full grid;
    # drawn behind the data
    plt.rcParams['axes.grid'] = True
    plt.rcParams['axes.grid.axis'] = 'y'
    plt.rcParams['axes.axisbelow'] = True
    plt.rcParams['grid.color'] = '#333333'
    plt.rcParams['grid.alpha'] = 0.12
    plt.rcParams['grid.linewidth'] = 0.7

    # Ticks -- short, outward, matching the thinner spine weight
    plt.rcParams['xtick.direction'] = 'out'
    plt.rcParams['ytick.direction'] = 'out'
    plt.rcParams['xtick.major.size'] = 3.5
    plt.rcParams['ytick.major.size'] = 3.5
    plt.rcParams['xtick.major.width'] = 0.9
    plt.rcParams['ytick.major.width'] = 0.9
    plt.rcParams['xtick.color'] = '#333333'
    plt.rcParams['ytick.color'] = '#333333'

    # Legend -- frameless by default, tighter marker/label spacing
    plt.rcParams['legend.frameon'] = False
    plt.rcParams['legend.handletextpad'] = 0.5
    plt.rcParams['legend.borderaxespad'] = 0.5
    plt.rcParams['legend.labelspacing'] = 0.35

    # Lines/markers -- slightly thinner default line, consistent marker size
    plt.rcParams['lines.linewidth'] = 1.8
    plt.rcParams['lines.markersize'] = 5

    # Export settings
    plt.rcParams['figure.dpi'] = 150       # on-screen/preview
    plt.rcParams['savefig.dpi'] = 300       # publication export
    plt.rcParams['savefig.bbox'] = 'tight'
    plt.rcParams['savefig.pad_inches'] = 0.05
    plt.rcParams['savefig.transparent'] = False

    # Configure seaborn to match. font='sans-serif' (the generic family), NOT
    # sans_stack[0] -- passing the literal preferred name here pins
    # rcParams['font.family'] to that exact string and bypasses the
    # font.sans-serif fallback list entirely, so an unavailable font_name
    # would silently break resolution again (the same failure mode this
    # function exists to fix) instead of falling back cleanly.
    #
    # rc=dict(plt.rcParams), NOT rc=plt.rcParams: seaborn's named 'ticks'
    # style dict sets axes.spines.top/right back to True, and passing the
    # live RcParams object (instead of a plain dict copy) let that win over
    # the axes.spines.top/right=False set above -- open axes silently
    # reverted to a full box. A plain dict copy applies as the override it's
    # supposed to be.
    sns.set_theme(context='notebook', style='ticks', font='sans-serif', rc=dict(plt.rcParams))

    resolved = next((f for f in sans_stack
                      if f in {fp.name for fp in __import__('matplotlib.font_manager', fromlist=['fontManager']).fontManager.ttflist}),
                     'DejaVu Sans (fallback)')
    print(f"Font requested '{font_name}' -> actually available/rendering as: '{resolved}'")
set_publication_font(font_name='Arial', base_size=13)

def load_data(root_directory, disease_filter, target_folders,
              stanford=False,
              with_ehr=False):
    """
    Load and preprocess all required data from specified folders
    """
    results = {}
    
    # Find folders matching the criteria
    all_folders = {}
    for dataset_name, folder_name in target_folders.items():
        folders = find_folders_with_subfolder(root_directory, folder_name)
        if stanford:
            all_folders[dataset_name] = [it for it in folders if (it.split("/")[-1] not in disease_filter) and ("MOM" in it)]
        else:
            all_folders[dataset_name] = [f for f in folders if f.split("/")[-1] in disease_filter]
        print(f"Found {len(all_folders[dataset_name])} folders for {dataset_name}")
    
    # Load MLP data
    all_mlp = load_training_data(
        all_folders['mlp'], target_folders['mlp'],
        version=1000,
        sampling_name="EHR fondation model"
    )
    
    #all_mlp['EHR/normalized-AUPRC'] = all_mlp['EHR/AUPRC']/all_mlp['Prevalence']
    if with_ehr:
        all_mlp["AUROC"] = all_mlp['MM/AUROC']
        all_mlp["AUPRC"] = all_mlp['MM/AUPRC']
    else:
        all_mlp["AUROC"] = all_mlp['Omics/AUROC']
        all_mlp["AUPRC"] = all_mlp['Omics/AUPRC']
    all_mlp['normalized-AUPRC'] = all_mlp['AUPRC']/all_mlp['Prevalence']
    
    all_mlp['ml_model'] = "MLP"
    
    # Load XGBoost data
    all_xgboost = []
    for path in all_folders['xgboost']:
        if with_ehr:
            full_path = os.path.join(path, target_folders['xgboost'], target_folders['mlp'] + "_all_models_results_xgboost_all_with_ehr.csv")
            full_path2 = os.path.join(path, target_folders['xgboost'], target_folders['mlp'] + "_all_models_results_xgboost_all_with_ehr_psm.csv")
            # full_path = os.path.join(path, target_folders['xgboost'], target_folders['mlp'] + "_results_xgboost_all_with_ehr.csv")

        else:
            full_path = os.path.join(path, target_folders['xgboost'], target_folders['mlp'] + "all_models_results_xgboost_all.csv")
            full_path2 = os.path.join(path, target_folders['xgboost'], target_folders['mlp'] + "all_models_results_xgboost_all_psm.csv")
            # full_path = os.path.join(path, target_folders['xgboost'], target_folders['mlp'] + "_results_xgboost_all.csv")
        if os.path.exists(full_path):
            df = pd.read_csv(full_path)
            all_xgboost.append(df)
        if os.path.exists(full_path2):
            print(full_path2)
            df = pd.read_csv(full_path2)
            all_xgboost.append(df)
    
    # Load ElasticNet data
    all_en = []
    for path in all_folders['en']:
        if with_ehr:
            full_path = os.path.join(path, target_folders['en'], target_folders['mlp'] + "_all_models_results_all_with_ehr.csv")
            full_path2 = os.path.join(path, target_folders['en'], target_folders['mlp'] + "_all_models_results_all_with_ehr_psm.csv")

            # full_path = os.path.join(path, target_folders['en'], target_folders['mlp'] + "_results_all_with_ehr.csv")
        else:
            full_path = os.path.join(path, target_folders['en'], target_folders['mlp'] + "_all_models_results_all.csv")
            full_path2 = os.path.join(path, target_folders['en'], target_folders['mlp'] + "_all_models_results_all_psm.csv")
            # full_path = os.path.join(path, target_folders['en'], target_folders['mlp'] + "_results_all.csv")
        
        if os.path.exists(full_path):
            df = pd.read_csv(full_path)
            all_en.append(df)
        if os.path.exists(full_path2):
            df = pd.read_csv(full_path2)
            all_en.append(df)
    # Process XGBoost data if any found        
    if all_xgboost:
        all_xgboost = pd.concat(all_xgboost)
        all_xgboost["method"] = all_xgboost["model"].tolist()
        all_xgboost["method"] = all_xgboost["method"].str.replace("Diversity", "SELECTA")
        all_xgboost['normalized-AUPRC'] = all_xgboost['AUPRC']/all_xgboost['Prevalence']
        all_xgboost['ml_model'] = "XGBoost"
        all_xgboost["fold"] = all_xgboost["fold"].str.replace("fold", "").astype(int)
    else:
        all_xgboost = pd.DataFrame()
    
    # Process ElasticNet data if any found
    if all_en:
        all_en = pd.concat(all_en)
        all_en["method"] = all_en["model"].tolist()
        all_en["method"] = all_en["method"].str.replace("Diversity", "SELECTA")
        all_en['normalized-AUPRC'] = all_en['AUPRC']/all_en['Prevalence']
        all_en['ml_model'] = "ElasticNet"
        if 'fold' in all_en.columns and all_en['fold'].dtype == object:
            all_en["fold"] = all_en["fold"].str.replace("fold", "").astype(int)
    else:
        all_en = pd.DataFrame()
    
    # Handle disease naming consistency for all datasets
    mapping_xg = {
        "All stroke": "Stroke", 
        "Chronic knidney disease": "CKD",
        "Chronic liver disease": "CLD",
        "All-cause dementia": "AD - other dementias",
        "Type-2 diabetes": "Type-2 Diabetes",
        "OTHER_RD":"Respiratory Diseases",
    "OTHER_GI":"Gastrointestinal Diseases",
        "JAUNDICE":"Jaundice",
        "ATELECTASIS":"Atelectasis",
        "Parkinson’s disease and parkinsonism":'PD - other parkinsonism',
        "Schizophrenia, schizotypal and delusional disorders":'Schizophrenia'
    }
    
    if not all_xgboost.empty:
        all_xgboost["Disease"] = all_xgboost["Disease"].replace(mapping_xg)
    
    if not all_en.empty:
        all_en["Disease"] = all_en["Disease"].replace(mapping_xg)
    
    tmp = all_mlp.groupby(["Disease","method"])["fold"].nunique().reset_index()
    print(tmp[tmp["fold"]!=5])
    tmp = all_xgboost.groupby(["Disease","method"])["fold"].nunique().reset_index()
    print(tmp[tmp["fold"]!=5])
    tmp = all_en.groupby(["Disease","method"])["fold"].nunique().reset_index()
    print(tmp[tmp["fold"]!=5])
    # Apply disease mapping if available
    if 'file_disease_mapping' in globals():
        # if not stanford:
        all_mlp["Disease"] = all_mlp["Disease"].map(file_disease_mapping)
        
        # if not all_xgboost.empty:
        #     all_xgboost["Disease"] = all_xgboost["Disease"].map(file_disease_mapping)
        
        # if not all_en.empty:
        #     all_en["Disease"] = all_en["Disease"].map(file_disease_mapping)
    all_mlp["method"] = all_mlp["method"].replace(method_mapping)
    all_xgboost["method"] = all_xgboost["method"].replace(method_mapping)
    all_en["method"] = all_en["method"].replace(method_mapping)

    # Remove rounds not present in all folds. This used to run before the
    # method_mapping rename above, so it matched no rows and only capped at 500.
    all_mlp = trim_to_rounds_in_all_folds(all_mlp)
    all_xgboost = trim_to_rounds_in_all_folds(all_xgboost)
    all_en = trim_to_rounds_in_all_folds(all_en)
    return {
        'mlp': all_mlp,
        'xgboost': all_xgboost,
        'en': all_en
    }



def plot_learning_curves(data_dict, outdir, metrics_config,
                         method_groups, 
                        window_sizes=[1, 10],
                         top_max=50,
                              size=(2, 5),
                         filter_samples=None):
    """
    Plot learning curves for different datasets and configurations
    """
    results = {}
    
    # Apply sample size filters if specified
    if filter_samples:
        for dataset, min_samples in filter_samples.items():
            if dataset in data_dict and not data_dict[dataset].empty:
                data_dict[dataset] = data_dict[dataset][data_dict[dataset]['Number of samples'] > min_samples]
    
    for metric_name, metric_config in metrics_config.items():
        for methods_name, methods_list in method_groups.items():
            for dataset_name, df in data_dict.items():
                if df.empty:
                    continue
                elif df.Disease.nunique()==1:
                    continue
                    
                # Set column name based on dataset and metric
                # if dataset_name in ['xgboost', 'en'] and metric_name in ['AUROC']:
                #     metric_col = metric_name
                # else:
                metric_col = metric_name
                if filter_samples:
                    df = df[df['Number of samples'] > min_samples]
                # Create window sizes loop
                for window_size in window_sizes:
                    # Set filename prefix based on smoothing window
                    prefix = "smoothed_" if window_size > 1 else ""
                    savename = f"{prefix}{dataset_name}_{metric_name.replace('/', '-')}_{methods_name}"
                    if df["Disease"].nunique() == 30:
                        size=(5, 6)
                    elif df["Disease"].nunique() == 6:
                        size = (2,3)
                    elif df["Disease"].nunique() == 5:
                        size = (2,3)
                    elif df["Disease"].nunique() == 10:
                        size = (2,5)
                    else:
                        print(df["Disease"].nunique())
                        size = (2,df["Disease"].nunique()//2)
                    # Create the plot
                    df =df.sort_values("Disease")
                    result = plot_active_learning_curves_without_fitting(
                        df,
                        x='Number of samples',
                        metr=metric_col,
                        methods=methods_list,
                        palette=PALETTE,
                        outdir=outdir,
                        savename=savename,
                        top_max=top_max,
                        window_size=window_size,
                        max_number_samples=metric_config.get('max_samples', {}).get(dataset_name, None),
                        size=size,
                        figsize=(30, 10),
                        xlim=None,
                        axis_toremove=[],
                        xlabel="Cohort size",
                        ylabel=metric_config.get('ylabel', metric_name)
                    )
                    result["ml_model"] = dataset_name
                    # Store results
                    results[(dataset_name, metric_name, methods_name, window_size)] = result.copy()
    
    return results

GAIN_SMOOTHING_SPAN = 1  # 1 = raw fold-averaged curves (original definition); EWMA span otherwise


def _smooth_curves(curves, met, keys, span=GAIN_SMOOTHING_SPAN):
    """EWMA-smooth each curve (grouped by `keys`) over cohort size, exactly as the displayed curves
    (plot_functions.get_smooth: ewm(span, adjust=False)) -- this is the original point-estimate
    derivation: smoothing avoids the AULC/gain number being jerked around by per-cohort-size
    randomness. Does NOT affect how the error bar is computed (see plot_mean_performance)."""
    if span <= 1:
        return curves
    curves = curves.sort_values(keys + ["Number of samples"]).copy()
    curves[met] = curves.groupby(keys)[met].transform(
        lambda s: s.ewm(span=span, adjust=False).mean())
    return curves


def plot_mean_performance(df, met, outdir,savename, smooth_span=GAIN_SMOOTHING_SPAN):
    """Per-disease relative gain over uniform (original definition): mean, across cohort sizes, of
    (method / uniform - 1) x 100 on the fold-averaged curve (raw with smooth_span=1, the default;
    EWMA-smoothed with smooth_span > 1).
    std_improvement = SD of that same ratio across cohort-size grid points (reverted from a
    fold-based SD: with n=5 folds and small/variable-prevalence diseases -- e.g. the Stanford
    neonatal settings -- a handful of folds gives an unrealistically noisy, unstable spread;
    grid-point SD trades true replicate variance for a stable, readable error bar, consistent
    with how the gain number itself is already smoothed across points).
    The absolute file holds the same thing in (method - uniform) units."""

    baseline_method = "Uniform"
    keys = ["method", "ml_model", "Disease"]

    def vs_uniform_pointwise(curves, extra=()):
        u = curves[curves.method == baseline_method].drop(columns="method") \
            .rename(columns={met: f"Uniform {met}"})
        m = curves[curves.method != baseline_method].merge(
            u, on=["ml_model", "Disease", "Number of samples", *extra])
        m["rel"] = (m[met] - m[f"Uniform {met}"]) / m[f"Uniform {met}"] * 100
        m["abs"] = m[met] - m[f"Uniform {met}"]
        return m

    curves = df.groupby(keys + ["Number of samples"])[met].mean().reset_index()
    curves = _smooth_curves(curves, met, keys, smooth_span)
    pointwise = vs_uniform_pointwise(curves)
    point = pointwise.groupby(keys)[["rel", "abs"]].mean().reset_index()
    spread = pointwise.groupby(keys)[["rel", "abs"]].std().reset_index()

    stats = point.merge(spread, on=keys, how="left", suffixes=("", "_sd"))

    improvement_stats = stats[keys + ["rel", "rel_sd"]].copy()
    improvement_stats.columns = ["method", "ml_model", "Disease", "mean_improvement", "std_improvement"]
    csv_path = os.path.join(outdir, f"{savename}_improvement_stats_{met}.csv")
    improvement_stats.to_csv(csv_path, index=False)

    improvement_stats2 = stats[keys + ["abs", "abs_sd"]].copy()
    improvement_stats2.columns = ["method", "ml_model", "Disease", "mean_improvement", "std_improvement"]
    csv_path = os.path.join(outdir, f"{savename}_improvement_stats_absolute_{met}.csv")
    improvement_stats2.to_csv(csv_path, index=False)
    print(f"Saved results to: {csv_path}")
    
    fig, ax = plt.subplots(figsize=(5, improvement_stats2.Disease.nunique()*1))
    style_axis_open(ax)

    # One shared row order (Z->A from the bottom, i.e. A->Z top to bottom, as in the
    # cohort-reduction panel). Points used to be placed with .cat.codes (A->Z from the
    # bottom) while the tick labels were written Z->A, so every label was reversed.
    disease_order = sorted(improvement_stats["Disease"].unique(), reverse=True)
    disease_positions = {d: i for i, d in enumerate(disease_order)}

    for it in ["SELECTA"]:  # Add more methods if needed: ,"coreset-coreset","badge-badge"
        for ml_name, ml in model_dataset_map.items():
            mk = markers[ml_name]
            
            # Get data for this method and model
            tmp = improvement_stats[(improvement_stats["method"] == it) & (improvement_stats["ml_model"] == ml)]
            tmp = tmp.sort_values("Disease", ascending=False)
            
            if not tmp.empty:
                disease_categories = tmp['Disease'].map(disease_positions)
                
                # Draw horizontal lines
                # ax.hlines(y=disease_categories+ offset[ml_name],
                #           xmin=0, xmax=tmp["mean_improvement"],
                #           color='#BABABA', alpha=0.5)
                
                # Plot scatter points
                scatter = ax.scatter(tmp["mean_improvement"], disease_categories + offset[ml_name], 
                                    color=model_color[ml], #PALETTE[it],
                                     s=100,
                                    label=ml_name, marker=mk)
                
                # Add error bars with offset
                ax.errorbar(tmp["mean_improvement"], disease_categories + offset[ml_name],
                           xerr=tmp["std_improvement"],
                           fmt='none', ecolor=model_color[ml], capsize=5, 
                           alpha=0.5, elinewidth=2)

    # Add reference lines
    ax.axvline(0, color='black', linestyle='--', linewidth=1)

    # Create a legend that doesn't have duplicate entries
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())
    
    # Set y-ticks to show the original disease names
    ax.set_yticks(range(len(disease_order)))
    ax.set_yticklabels(disease_order)
    if met.upper() == "AUROC":
        ax.set_xlim(-8,15)
    elif met.upper() == "NORMALIZED-AUPRC":
        ax.set_xlim(-50,100)
    plt.xlabel(f'Mean {met} improvement (%)')
    # plt.title(f'Mean relative {met} improvement over random selection (%)')
    # plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{savename}_mean_percentage_perf_improvement_{met}.svg"))
    
    plt.show()



def plot_cohort_reduction_for_same_performance(df, met, outdir, savename, show_diagnostic=True):
    """
    Compute and plot the % cohort size reduction SELECTA achieves vs uniform  
    to reach the same performance (metric).
    """

    baseline_method = "Uniform"
    target_method = "SELECTA"

    df_results = []
    diagnostic_data = []
    excluded = []
    all_diseases = sorted(df.Disease.unique())

    for disease in all_diseases:
        for ml in df["ml_model"].unique():
            tmp_random = df[
                (df.Disease == disease) & 
                (df["ml_model"] == ml) & 
                (df["method"] == baseline_method)
            ].sort_values("Number of samples")

            tmp_selecta = df[
                (df.Disease == disease) & 
                (df["ml_model"] == ml) & 
                (df["method"] == target_method)
            ].sort_values("Number of samples")

            if tmp_random.empty or tmp_selecta.empty:
                continue

            # # Interpolate: performance → samples (inverse of learning curve)
            # f_random_inv = interpolate.interp1d(
            #     tmp_random[met], tmp_random["Number of samples"], fill_value="extrapolate"
            # )
            # f_selecta_inv = interpolate.interp1d(
            #     tmp_selecta[met], tmp_selecta["Number of samples"], fill_value="extrapolate"
            # )


            # Fit monotonic increasing curve: performance -> samples
            f_random, levels_r = isotonic_inverse(tmp_random[met], tmp_random["Number of samples"])
            f_selecta, levels_s = isotonic_inverse(tmp_selecta[met], tmp_selecta["Number of samples"])

            # A curve that does not rise with cohort size collapses to one or two isotonic
            # blocks; inverting it gives an arbitrary reduction, so report it as NA.
            if min(levels_r, levels_s) < MIN_ISOTONIC_LEVELS:
                print(f"Excluded from cohort reduction (flat {met} curve): {disease} / {ml} "
                      f"(isotonic levels: Uniform={levels_r}, SELECTA={levels_s})")
                excluded.append({"Disease": disease, "ml_model": ml,
                                 "levels_uniform": levels_r, "levels_selecta": levels_s})
                continue

            # Define overlapping performance range
            perf_min = max(tmp_random[met].min(), tmp_selecta[met].min())
            perf_max = min(tmp_random[met].max(), tmp_selecta[met].max())
            if perf_min >= perf_max:
                continue  # no overlap
            perf_range = np.linspace(perf_min, perf_max, 50)

            # Compute cohort sizes and % reduction
            samples_random = f_random(perf_range)
            samples_selecta = f_selecta(perf_range)
            reduction = (samples_random - samples_selecta) * 100 / samples_random

            df_tmp = pd.DataFrame({
                "Disease": disease,
                "ml_model": ml,
                "Performance": perf_range,
                "% Reduction": reduction
            })
            df_results.append(df_tmp)

            if show_diagnostic:
                diagnostic_data.append({
                    "Disease": disease,
                    "ml_model": ml,
                    "perf_range": perf_range,
                    "reduction": reduction,
                    "samples_random": tmp_random["Number of samples"],
                    "samples_selecta": tmp_selecta["Number of samples"],
                    "perf_random": tmp_random[met],
                    "perf_selecta": tmp_selecta[met],
                })

    if not df_results:
        print("No valid overlapping performance ranges found.")
        return

    df_results = pd.concat(df_results, ignore_index=True)

    # Aggregate mean ± std of % reduction
    reduction_stats = (
        df_results.groupby(["Disease", "ml_model"])["% Reduction"]
        .agg(['mean', 'std'])
        .reset_index()
        .rename(columns={"mean": "mean_reduction", "std": "std_reduction"})
        .sort_values("mean_reduction", ascending=False)
    )
    csv_path = os.path.join(outdir, f"{savename}_reduction_stats_{met}.csv")
    reduction_stats.to_csv(csv_path, index=False)
    pd.DataFrame(excluded, columns=["Disease", "ml_model", "levels_uniform", "levels_selecta"]).to_csv(
        os.path.join(outdir, f"{savename}_reduction_excluded_{met}.csv"), index=False)
    # --- Main plot ---
    fig, ax = plt.subplots(figsize=(5, len(all_diseases)*1))
    style_axis_open(ax)
    all_diseases = sorted(all_diseases)  # A → Z
    all_diseases.reverse()
    disease_positions = {d: i for i, d in enumerate(all_diseases)}

    for ml_name, ml in model_dataset_map.items():
        mk = markers[ml_name]
        tmp = reduction_stats[reduction_stats["ml_model"] == ml]
        tmp = tmp.sort_values("Disease", ascending=False)
        if tmp.empty:
            continue

        y_pos = tmp["Disease"].map(disease_positions)
        ax.scatter(tmp["mean_reduction"], y_pos + offset[ml_name],
                   color=model_color[ml], s=100, label=ml_name, marker=mk)
        ax.errorbar(tmp["mean_reduction"], y_pos + offset[ml_name],
                    xerr=tmp["std_reduction"], fmt="none", 
                    ecolor=model_color[ml], alpha=0.5, capsize=5)

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(all_diseases)))
    ax.set_xlim(-120,120)
    ax.set_yticklabels(all_diseases)
    ax.set_xlabel(f"% Cohort size reduction at equal {met}")
    # ax.set_title(f"Mean cohort size reduction to achieve same {met}")
    ax.legend(frameon=False)
    # plt.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    plt.savefig(os.path.join(outdir, f"{savename}_cohort_size_reduction_same_{met}.svg"))
    plt.show()

    
                # --- 3 PLOTS PER DISEASE (ONE PER MODEL) ---
    if show_diagnostic and diagnostic_data:
        for disease in all_diseases:
            # Filter data for this disease
            disease_data = [d for d in diagnostic_data if d["Disease"] == disease]
            if not disease_data:
                continue
                
            # Get unique ML models for this disease
            ml_models = list(set(d["ml_model"] for d in disease_data))
            
            # 3 SUBPLOTS (one per model)
            fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
            fig.suptitle(f"{disease}", fontsize=24)
            
            # for idx, ml in enumerate(ml_models):
            for idx, (ml_name, ml) in enumerate(model_dataset_map.items()):
                ax = axes[idx]
                ax.set_title(f"{ml_name}", fontsize=24)
                ax.set_xlabel(f"{met}")
                ax.set_ylabel("Number of samples")
                style_axis_open(ax)
                
                # Get data for this model (absent if excluded as a flat curve)
                data = next((d for d in disease_data if d["ml_model"] == ml), None)
                if data is None:
                    ax.text(0.5, 0.5, "NA (flat curve)", transform=ax.transAxes,
                            ha="center", va="center", fontsize=16, color="grey")
                    continue
                color_ml = model_color.get(ml, "gray")
                
                # --- Get interpolation functions ---
                tmp_random = df[(df.Disease == disease) & (df["ml_model"] == ml) & 
                               (df["method"] == baseline_method)].sort_values("Number of samples")
                tmp_selecta = df[(df.Disease == disease) & (df["ml_model"] == ml) & 
                                (df["method"] == target_method)].sort_values("Number of samples")
            
                # Rebuild interpolators (SAME AS MAIN, same 50-point grid so the
                # per-panel % matches the reduction table)
                f_random, _ = isotonic_inverse(tmp_random[met], tmp_random["Number of samples"])
                f_selecta, _ = isotonic_inverse(tmp_selecta[met], tmp_selecta["Number of samples"])

                perf_min = max(tmp_random[met].min(), tmp_selecta[met].min())
                perf_max = min(tmp_random[met].max(), tmp_selecta[met].max())
                perf_range = np.linspace(perf_min, perf_max, 50)
                
                # RAW DATA POINTS
                ax.plot(tmp_random[met], tmp_random["Number of samples"], 'o', 
                        color=PALETTE["Uniform"], alpha=0.8, markersize=2)#, label="Uniform raw")
                ax.plot(tmp_selecta[met], tmp_selecta["Number of samples"], 's',
                        color=PALETTE["SELECTA"], alpha=0.8, markersize=2)#, label="SELECTA raw")

                # INTERPOLATED CURVES (THICK!)
                samples_interp_r = f_random(perf_range)
                samples_interp_s = f_selecta(perf_range)
                ax.plot(perf_range, samples_interp_r, '-', color=PALETTE["Uniform"], lw=1,
                        label="Uniform", alpha=0.9)
                ax.plot(perf_range, samples_interp_s, '-', color=PALETTE["SELECTA"], lw=1, 
                        label="SELECTA", alpha=0.9)
                
                reduction = (samples_interp_r - samples_interp_s) * 100 / samples_interp_r
                mean_reduction = np.mean(reduction)
                ax.fill_between(perf_range, samples_interp_s, samples_interp_r, 
                               alpha=0.4, color="grey", 
                               label=f"{mean_reduction:.0f}% reduction")
                
                # Legend for THIS model only
                ax.legend(loc="upper left", fontsize=16)
            
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"{savename}_diagnostic_{disease}_{met}.svg"))
            plt.show()
    
    # Print variance overview
    print(" High variance (>10%) combinations:")
    print(reduction_stats[reduction_stats["std_reduction"] > 10].round(2))

    

def plot_cohort_reduction(df, met, outdir,savename):
    df_results = pd.DataFrame(columns=["Disease","uniform maximum","cohort size SELECTA",
                                       "cohort size uniform","ml_model"])
    for it in df.Disease.unique():
        for ml in df["ml_model"].unique():
            tmp = df[(df.Disease==it)&(df["ml_model"]==ml)]
            tmp_r = tmp[tmp.method=="Uniform"].sort_values("Number of samples")
            max_r = tmp_r["maximum"].unique().tolist()[-1]#*0.99
            tmp_d = tmp[tmp.method=="SELECTA"].sort_values("Number of samples")
            x_r = tmp_r[tmp_r["smoothed"] >=max_r]["Number of samples"].min()
            x_d = tmp_d[tmp_d["smoothed"] >=max_r]["Number of samples"].min()
            df_results.loc[len(df_results),:] = [it,max_r,x_d,x_r,ml]
    
    df_results["Difference"] = df_results["cohort size SELECTA"] - df_results["cohort size uniform"]
    df_results["% Reduction"] = df_results["Difference"]*100/df_results["cohort size uniform"]

    all_diseases = sorted(df.Disease.unique())
    df_results = df_results.sort_values("% Reduction")
    df_results.sort_values("Disease")
    
    fig, ax = plt.subplots(figsize=(5, len(all_diseases)*1))
    style_axis_open(ax)

    df_results = df_results.sort_values("% Reduction", ascending=False)
    
    
    toplot2  = pd.pivot_table(data=df_results, values="% Reduction", index=['Disease'],
                           columns=["ml_model"]).reset_index()
    toplot2 = toplot2.sort_values("Disease", ascending=False) #Improvement_%s'%(it), ascending=True)


    toplot2["Disease"] = pd.Categorical(
                toplot2["Disease"],
                    categories=all_diseases,
                    ordered=True
                )

    # Then get the category codes
    disease_categories = toplot2["Disease"].cat.codes
    for ml_name, ml in model_dataset_map.items():
        mk = markers[ml_name]

        # disease_categories = toplot2['Disease'].astype('category').cat.codes

        # ax.hlines(y=disease_categories+ offset[ml_name],
        #           xmin=0,
        #           xmax=toplot2[ml], #'Improvement_%s'%(it)],
        #       color=model_color[ml])#, alpha=0.5)
    
        ax.scatter(toplot2[ml], disease_categories + offset[ml_name], 
                   color=model_color[ml],# PALETTE["SELECTA"],
                   s=100,
                  label=ml_name, marker =mk)


       # Add reference lines
    ax.axvline(0, color='black', linestyle='--', linewidth=1)

    # Create a legend that doesn't have duplicate entries
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())
    
    # Set y-ticks to show the original disease names
    if not tmp.empty:
        ax.set_yticks(range(len(toplot2['Disease'])))
        ax.set_yticklabels(toplot2['Disease'])
    # ax.set_xlim(-100,10)
    plt.xlabel('Cohort size reduction (%s) (%%)'%met)
    plt.savefig(os.path.join(outdir, f"{savename}_percentage_cohort_reduction_"+met +".svg"))
    plt.show()
    
def plot_sample_size_max_benefit_bar(df, met, outdir, savename):
    """
    Barplot: For each disease and ML model, show the cohort size (number of samples)
    where SELECTA achieves the *maximum performance benefit* (% improvement)
    compared to the random baseline.
    """

    baseline_method = "Uniform"
    target_method = "SELECTA"

    results = []

    for disease in df.Disease.unique():
        for ml in df["ml_model"].unique():
            tmp_random = df[
                (df.Disease == disease)
                & (df["ml_model"] == ml)
                & (df["method"] == baseline_method)
            ].copy()
            tmp_selecta = df[
                (df.Disease == disease)
                & (df["ml_model"] == ml)
                & (df["method"] == target_method)
            ].copy()

            if tmp_random.empty or tmp_selecta.empty:
                continue

            # Align on real cohort sizes
            merged = pd.merge(
                tmp_selecta[["Number of samples", met]],
                tmp_random[["Number of samples", met]],
                on="Number of samples",
                suffixes=("_sel", "_rand"),
                how="inner",
            )

            if merged.empty:
                continue

            # Compute % improvement (SELECTA vs random)
            merged["% Improvement"] = (merged[met + "_sel"] - merged[met + "_rand"]) * 100 / merged[met + "_rand"]

            # Find cohort size with maximum improvement (max benefit)
            idx_max = merged["% Improvement"].idxmax()
            max_row = merged.loc[idx_max]
            
            results.append({
                "Disease": disease,
                "ml_model": ml,
                "Number of samples": max_row["Number of samples"],
                "% Improvement": max_row["% Improvement"]
            })

    df_results = pd.DataFrame(results)
    if df_results.empty:
        print("No valid data for plotting.")
        return

    # Sort diseases
    diseases = sorted(df_results["Disease"].unique())
    diseases.reverse()
    x = np.arange(len(diseases))  # positions for bar groups

    fig, ax = plt.subplots(figsize=(8, max(15, len(diseases)*0.5)))
    width = 0.2
    offsets = np.linspace(-width, width, len(model_dataset_map))

    for i, (ml_name, ml) in enumerate(model_dataset_map.items()):
        tmp = df_results[df_results["ml_model"] == ml].set_index("Disease")
        tmp = tmp.sort_values("Disease", ascending=False)

        heights = [tmp.loc[d, "Number of samples"] if d in tmp.index else 0 for d in diseases]
        improvements = [tmp.loc[d, "% Improvement"] if d in tmp.index else np.nan for d in diseases]

        bars = ax.barh(x + offsets[i], heights, height=width,
                       label=ml_name, color=model_color.get(ml, "gray"))

        # Add % improvement annotations
        for bar, imp in zip(bars, improvements):
            if not np.isnan(imp):
                ax.text(
                    bar.get_width() + 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{imp:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=12,
                    color="black",
                )

    ax.set_yticks(x)
    ax.set_yticklabels(diseases)
    ax.set_xlabel("Cohort size (number of samples)")
    ax.set_title(f"Cohort size where SELECTA achieves maximal % improvement vs uniform ({met})")
    ax.legend(frameon=False)
    style_axis_open(ax)

    os.makedirs(outdir, exist_ok=True)
    plt.savefig(os.path.join(outdir, f"{savename}_sample_size_max_benefit_bar_{met}.svg"))
    plt.show()


def compute_and_plot_learning_rate(df, metric, outdir, savename="learning_rate",
                                   max_sample_size=200,
                                   window_size=10):
    """
    Compute and plot the learning rate (rate of improvement) for different models and methods,
    with direct comparisons between SELECTA and uniform sampling.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing model results with columns:
        method, Number of samples, metric, Disease, ml_model
    metric : str
        Performance metric to analyze (e.g. 'AUROC', 'normalized-AUPRC')
    outdir : str
        Directory to save output figures
    savename : str
        Prefix for saved figure files
    max_sample_size : int
        Maximum sample size to include in analysis
    window_size : int
        Window size for calculating learning rate (smaller = more detailed but noisier)
    """

    
    # Create directory if it doesn't exist
    os.makedirs(outdir, exist_ok=True)
    
    # Filter data by maximum sample size
    df = df[df["Number of samples"] <= max_sample_size].copy()
    
    # Dictionary to store learning rates for all method-model combinations
    learning_rates_dict = {}
    
    # Lists to store data for the combined bar plot
    all_disease_data = []
    
    # Process each model
    for model_name in df['ml_model'].unique():
        model_df = df[df['ml_model'] == model_name]
        
        # Create a figure for this model showing both methods on the same plot
        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Process each method
        methods = ["SELECTA", "Uniform"]
        for method in methods:
            method_df = model_df[model_df.method == method]
            
            # Create a DataFrame to store learning rates for all diseases
            learning_rates = []
            
            # Process each disease
            for disease in method_df.Disease.unique():
                disease_df = method_df[method_df.Disease == disease]
                
                # Sort by number of samples
                disease_df = disease_df.sort_values("Number of samples")
                
                # Group by sample size and calculate mean performance
                grouped = disease_df.groupby("Number of samples")[metric].mean().reset_index()
                
                if len(grouped) <= window_size:
                    continue
                
                # Calculate learning rate (derivative of performance with respect to samples)
                x = grouped["Number of samples"].values
                y = grouped[metric].values
                
                # Calculate the gradient using a sliding window
                rates = []
                sample_sizes = []
                
                for i in range(len(x) - window_size):
                    # Get window data
                    x_window = x[i:i+window_size+1]
                    y_window = y[i:i+window_size+1]
                    
                    # Calculate slope (learning rate)
                    if x_window[-1] > x_window[0]:  # Avoid division by zero
                        rate = (y_window[-1] - y_window[0]) / (x_window[-1] - x_window[0])
                        rates.append(rate)
                        # Use the middle point of the window as the x-coordinate
                        sample_sizes.append(x_window[window_size//2])
                
                # Store results with disease information
                for sample_size, rate in zip(sample_sizes, rates):
                    learning_rates.append({
                        'Disease': disease,
                        'Method': method,
                        'Sample Size': sample_size,
                        'Learning Rate': rate
                    })
            
            # Create DataFrame with all learning rates for this method
            if learning_rates:
                learning_rates_df = pd.DataFrame(learning_rates)
                learning_rates_dict[(model_name, method)] = learning_rates_df
                
                # Calculate mean learning rate across all diseases
                mean_rate = learning_rates_df.groupby('Sample Size')['Learning Rate'].mean().reset_index()
                
                # Calculate standard error of the mean for error bars
                sem_rate = learning_rates_df.groupby('Sample Size')['Learning Rate'].sem().reset_index()
                sem_rate.columns = ['Sample Size', 'SEM']
                
                # Merge mean and SEM
                mean_rate = mean_rate.merge(sem_rate, on='Sample Size')
                
                # Plot mean learning rate with confidence band
                ax.plot(mean_rate['Sample Size'], mean_rate['Learning Rate'], 
                        linewidth=1, color=PALETTE[method], label=method)
                
                # Add shaded confidence band (±1 SEM)
                ax.fill_between(
                    mean_rate['Sample Size'],
                    mean_rate['Learning Rate'] - mean_rate['SEM'],
                    mean_rate['Learning Rate'] + mean_rate['SEM'],
                    color=PALETTE[method], alpha=0.2
                )
        
        # Customize the plot
        ax.set_xlabel('Number of Samples')
        ax.set_ylabel(f'Learning Rate ({metric} improvement per sample)')
        ax.set_title(f'Learning Rate Comparison for {model_name}')
        ax.legend()
        style_axis_open(ax)
        
        # Add horizontal line at y=0
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # Format y-axis to show scientific notation if values are very small
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2e'))
        
        # Save figure
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{savename}_{model_name}_{metric}_learning_rate_comparison.svg"))
        plt.show()
        
        # Collect data for the combined bar plot
        if all((model_name, method) in learning_rates_dict for method in methods):
            # Get data for both methods
            selecta_data = learning_rates_dict[(model_name, "SELECTA")]
            random_data = learning_rates_dict[(model_name, "Uniform")]
            
            # Calculate mean learning rate by disease for each method
            selecta_by_disease = selecta_data.groupby('Disease')['Learning Rate'].mean().reset_index()
            selecta_by_disease_sem = selecta_data.groupby('Disease')['Learning Rate'].sem().reset_index()
            selecta_by_disease_sem.columns = ['Disease', 'SEM_SELECTA']
            
            random_by_disease = random_data.groupby('Disease')['Learning Rate'].mean().reset_index()
            random_by_disease_sem = random_data.groupby('Disease')['Learning Rate'].sem().reset_index()
            random_by_disease_sem.columns = ['Disease', 'SEM_Uniform']
            
            # Merge the data including SEM for error bars
            merged_data = selecta_by_disease.merge(
                random_by_disease, 
                on='Disease', 
                suffixes=('_SELECTA', '_Uniform')
            )
            
            # Add error information
            merged_data = merged_data.merge(selecta_by_disease_sem, on='Disease')
            merged_data = merged_data.merge(random_by_disease_sem, on='Disease')  # adds SEM_Uniform
            
            # Add model information to merged data
            merged_data['Model'] = model_name
            
            # Store for combined plot
            all_disease_data.append(merged_data)
            
            # Create a scatter plot comparing learning rates at different sample sizes
            fig, ax = plt.subplots(figsize=(10, 10))
            
            # Get common sample sizes
            selecta_samples = set(selecta_data['Sample Size'])
            random_samples = set(random_data['Sample Size'])
            common_samples = selecta_samples.intersection(random_samples)
            
            # Filter for common sample sizes and calculate mean learning rate for each
            selecta_mean = selecta_data[selecta_data['Sample Size'].isin(common_samples)].groupby('Sample Size')['Learning Rate'].mean()
            random_mean = random_data[random_data['Sample Size'].isin(common_samples)].groupby('Sample Size')['Learning Rate'].mean()
            
            # Create a merged DataFrame
            comparison_df = pd.DataFrame({
                'Sample Size': list(common_samples),
                'SELECTA': [selecta_mean.get(size, np.nan) for size in common_samples],
                'Uniform': [random_mean.get(size, np.nan) for size in common_samples]
            }).dropna()
            
            # Calculate overall p-value comparing SELECTA vs random learning rates
            # Pair data by sample size
            selecta_values = comparison_df['SELECTA'].values
            random_values = comparison_df['Uniform'].values
            
            if len(selecta_values) >= 5:
                stat, p_value = wilcoxon(selecta_values, random_values)
                test_name = "Wilcoxon signed-rank test"
            else:
                stat, p_value = ttest_rel(selecta_values, random_values)
                test_name = "Paired t-test"
            
            # Create scatter plot
            scatter = ax.scatter(
                comparison_df['SELECTA'],
                comparison_df['Uniform'],
                c=comparison_df['Sample Size'],  # Color by sample size
                cmap='viridis',
                s=40,
                alpha=0.7
            )
            
            # Add a diagonal line for reference
            min_val = min(comparison_df['SELECTA'].min(), comparison_df['Uniform'].min())
            max_val = max(comparison_df['SELECTA'].max(), comparison_df['Uniform'].max())
            ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5)
            
            # Add colorbar to show sample size
            cbar = plt.colorbar(scatter)
            cbar.set_label('Sample Size')
            
            # Add p-value annotation to the plot
            # p_text = f"{test_name}: p = {p_value:.3e}"
            p_text = f"P = {p_value:.3e}"
            # if p_value < 0.05:
            #     p_text += " *"
            #     if p_value < 0.01:
            #         p_text += "*"
            #         if p_value < 0.001:
            #             p_text += "*"
            
            # Position the p-value text in the top left
            ax.text(0.05, 0.90, p_text, transform=ax.transAxes, fontsize=12,
                   bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'))
            
            # Customize plot
            ax.set_xlabel('SELECTA Learning Rate')
            ax.set_ylabel('Uniform Learning Rate')
            ax.set_title(f'SELECTA vs Uniform Learning Rate Comparison - {model_name}')
            ax.set_aspect('equal')
            style_axis_open(ax)
            
            # Format axes to show scientific notation
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.2e'))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.2e'))
            
            # Add annotations for points above/below the diagonal
            # for i, row in comparison_df.iterrows():
            #     if abs(row['SELECTA'] - row['random']) > (max_val - min_val) * 0.1:  # Only label significant differences
            #         ax.annotate(
            #             f"{int(row['Sample Size'])}",
            #             (row['SELECTA'], row['random']),
            #             xytext=(5, 5),
            #             textcoords='offset points'
            #         )
            
            # Save figure
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"{savename}_{model_name}_{metric}_selecta_vs_random_scatter.svg"))
            plt.show()
    
    # Create a combined plot showing learning rate differences across models
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Track if we have models to plot
    has_models_to_plot = False
    
    for model_key in df['ml_model'].unique():
        if all((model_key, method) in learning_rates_dict for method in methods):
            has_models_to_plot = True
            
            # Get the display name for this model
            display_name = model_key
            mapped_key = model_dataset_map[model_key]
            color = model_color[mapped_key]
       
            
            # Get data for both methods
            selecta_data = learning_rates_dict[(model_key, "SELECTA")]
            random_data = learning_rates_dict[(model_key, "Uniform")]
            
            # Calculate mean difference in learning rate at each sample size
            selecta_mean = selecta_data.groupby('Sample Size')['Learning Rate'].mean()
            random_mean = random_data.groupby('Sample Size')['Learning Rate'].mean()
            
            # Get common sample sizes
            common_samples = sorted(set(selecta_mean.index).intersection(set(random_mean.index)))
            
            # Calculate differences for common sample sizes
            differences = []
            for sample in common_samples:
                if sample in selecta_mean and sample in random_mean:
                    differences.append({
                        'Sample Size': sample,
                        'Difference': selecta_mean[sample] - random_mean[sample]
                    })
            
            if differences:
                diff_df = pd.DataFrame(differences)
                
                # Get the marker for this model
                marker = markers.get(display_name, 'o')
                
                # Plot the difference line
                ax.plot(
                    diff_df['Sample Size'], 
                    diff_df['Difference'],
                    label=f"{display_name}",
                    marker=marker,
                    markevery=5,
                    color=color
                )
    
    # Only customize and save the plot if we have data
    if has_models_to_plot:
        # Customize plot
        ax.set_xlabel('Number of Samples')
        ax.set_ylabel(f'Learning Rate Difference (SELECTA - uniform)')
        ax.set_title(f'Difference in Learning Rate (SELECTA vs uniform)')
        ax.legend()
        style_axis_open(ax)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # Format y-axis
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2e'))
        
        # Save figure
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{savename}_all_models_{metric}_learning_rate_difference.svg"))
        plt.show()
    
    # Define hatch patterns for different methods
    hatch_patterns = {
        "SELECTA": "",  # No hatching for SELECTA
        "Uniform": "//"    # Diagonal hatching for uniform
    }
    
    # Now create the combined bar plot with all models
    if all_disease_data:
        # Combine all the data
        combined_df = pd.concat(all_disease_data, ignore_index=True)
        
        # Get unique diseases and models
        diseases = sorted(combined_df['Disease'].unique())
        models = combined_df['Model'].unique()
        
        # Determine the maximum number of bars per disease
        num_models = len(models)
        bar_width = 0.35
        spacing = 0.05
        group_width = num_models * bar_width * 2 + spacing * (num_models - 1)
        
        # Create figure with adjusted size based on number of diseases
        fig, ax = plt.subplots(figsize=(12, max(10, len(diseases)*0.8)))
        
        # Compute positions for disease groups
        disease_positions = np.arange(len(diseases)) * (group_width + 1.0)
        
        # Setup legend handles
        legend_handles = []
        
        # Plot bars for each model
        for i, model in enumerate(models):
            model_data = combined_df[combined_df['Model'] == model]
            
            # Get color for this model
            try:
                mapped_key = model_dataset_map[model]
                color = model_color[mapped_key]
            except:
                # Fallback color if mapping doesn't exist
                color = f'C{i}'
            
            # Create patches for legend
            selecta_patch = mpatches.Patch(color=color, hatch=hatch_patterns["SELECTA"], label=f"{model} (SELECTA)")
            random_patch = mpatches.Patch(color=color, hatch=hatch_patterns["Uniform"], label=f"{model} (Uniform)")
            legend_handles.extend([selecta_patch, random_patch])

            for j, disease in enumerate(diseases):
                disease_data = model_data[model_data['Disease'] == disease]
                if not disease_data.empty:
                    # Position for SELECTA bar
                    selecta_pos = disease_positions[j] + (i * (2 * bar_width + spacing))

                    # Position for Uniform bar
                    random_pos = selecta_pos + bar_width

                    # Plot SELECTA bar
                    ax.barh(
                        selecta_pos,
                        disease_data['Learning Rate_SELECTA'].values[0],
                        height=bar_width,
                        color=color,
                        edgecolor='black',
                        linewidth=1,
                        hatch=hatch_patterns["SELECTA"],
                        xerr=disease_data['SEM_SELECTA'].values[0],
                        error_kw=dict(elinewidth=1, ecolor='black', capsize=2),
                    )

                    # Plot Uniform bar
                    ax.barh(
                        random_pos,
                        disease_data['Learning Rate_Uniform'].values[0],
                        height=bar_width,
                        color=color,
                        edgecolor='black',
                        linewidth=1,
                        hatch=hatch_patterns["Uniform"],
                        xerr=disease_data['SEM_Uniform'].values[0],
                        error_kw=dict(elinewidth=1, ecolor='black', capsize=2),
                    )
        
        # Add a vertical line at x=0
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.5)
        
        # Set disease labels at the correct positions
        ax.set_yticks(disease_positions + group_width/2 - bar_width/2)
        ax.set_yticklabels(diseases)
        
        # Format x-axis for readability
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2e'))
        
        # Add labels and customize plot
        ax.set_xlabel(f'Mean Learning Rate ({metric} improvement per sample)')
        ax.set_title(f'Learning Rate Comparison by Disease and Model')
        
        # Add legend with custom handles
        ax.legend(handles=legend_handles, loc='center right',
                 ncol=1, borderaxespad=0, fontsize=14)

        # Create legend handles for models and methods
        legend_handles = []
        
        
        # Add colored squares for models
        for model_name, color in model_color.items():
            model_patch = mpatches.Patch(color=color, label=model_name)
            legend_handles.append(model_patch)
        
        # 2. Add method handles with hash patterns (using gray color for clarity)
        selecta_patch = mpatches.Patch(facecolor='white', edgecolor='black', hatch="", label="SELECTA")
        random_patch = mpatches.Patch(facecolor='white', edgecolor='black', hatch="//", label="Uniform")
        legend_handles.extend([selecta_patch, random_patch])
        
        # Create the legend with the handles
        ax.legend(handles=legend_handles, loc='center right', # bbox_to_anchor=(1.0, -0.05),
                  ncol=1, borderaxespad=0, fontsize=14)

        style_axis_open(ax)
        
        # Save figure
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{savename}_combined_{metric}_learning_rate_by_disease.svg"))
        plt.show()
    
    return learning_rates_dict

def plot_statistical_comparison(df,met, outdir,savename,
                              list_compare = [
                                    "Uniform",
                                    "PSM-SELECTA", "PSM-Uniform", "Coreset",
                                    "Entropy", "Badge"],
                               reference="SELECTA"):
    """
    Create statistical comparison plots between SELECTA and other methods,
    with separate figures for each ml_model.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with columns: method, Number of samples, AUROC (containing AULC values), 
        smoothed, Disease, ml_model, maximum
    outdir : str
        Directory to save output figures
    """

    
    
    for  mt in list_compare:
        it = mt.split("-")[0]
        PALETTE["vs %s"%mt] = PALETTE[mt]
    # Process each model separately
    for model in df['ml_model'].unique():
        model_df = df[df['ml_model'] == model]
        
        df_res = pd.DataFrame(columns=["Cohort size", "pvalues", "log2FC", "Metrics", "Method"])
            
        for iteration in range(50, 500, 10):
                # Filter data for this iteration (cohort size)
                iter_df = model_df[model_df["Number of samples"] == iteration]
                
                # Skip if insufficient data
                if len(iter_df) == 0:
                    continue
                
                # Prepare data for comparison
                tot = pd.DataFrame(columns=["method", "disease", met])
                
                # Group by method and disease, getting the metric values
                for it in iter_df.method.unique():
                    if it not in [reference] + list_compare:
                        continue
                        
                    for dis in iter_df.Disease.unique():
                        dft = iter_df[(iter_df.method == it) & (iter_df.Disease == dis)]
                        
                        if not dft.empty:
                            tot.loc[len(tot), :] = [it, dis, dft[met].mean()]
                
                # Skip if no data for reference
                if reference not in tot.method.unique():
                    continue
                
                # Create pivot table for analysis
                toplot2 = pd.pivot_table(data=tot, 
                                        index=["disease"], 
                                        columns=["method"], 
                                        values=met).reset_index()
                
                toplot2 = toplot2.sort_values(reference).reset_index(drop=True)
                      
                # Calculate statistical comparisons
                all_ps = []
                available_methods = [m for m in list_compare if m in toplot2.columns and m !=reference]
                
                for md in available_methods:
                    _, p_tmp = wilcoxon(toplot2[reference].tolist(), 
                                      toplot2[md].tolist())
                    all_ps.append(p_tmp)
                
                # Apply multiple testing correction
                if all_ps:
                    _, pvals, _, _ = statsmodels.stats.multitest.multipletests(all_ps, method='fdr_bh')
                    
                    # Store results
                    for ix, md in enumerate(available_methods):
                        FC = np.log2(toplot2[reference].mean() / toplot2[md].mean())
                        df_res.loc[len(df_res), :] = [iteration, pvals[ix], FC, met, f"vs {md}"]
                
                # Create visualization
                tmp = toplot2.melt(id_vars=['disease'], 
                                  value_vars=[reference] + available_methods)
                
                tmp["value"] = tmp["value"].astype(float)
        if len(df_res) >0:
            if tmp["method"].nunique() ==2:
              fig, ax = plt.subplots(figsize=(3, 4))  
            else:
                fig, ax = plt.subplots(figsize=(4, 6))
            
            sns.boxplot(data=tmp, ax=ax, y="method", x="value", hue="method", 
                       palette=PALETTE)
            
            # Set up statistical annotation
            pairs = [(reference, md) for md in available_methods]
            
            try:
                annotator = Annotator(ax=ax, pairs=pairs, data=tmp, y="method", 
                                    x="value", orient='h')
                annotator.configure(test='Wilcoxon', text_format='star', 
                                  loc='outside', comparisons_correction='fdr_bh')
                annotator.apply_and_annotate()
            except Exception as e:
                print(f"Error in annotation: {e}")
            
            ax.set_xlabel(f"Mean {met}")
            ax.set_title(f"{model} - Cohort size: {iteration}")
            plt.tight_layout()
            
            # Save the figure
            plt.savefig(os.path.join(outdir, f"{savename}_{model}_{met}_{iteration}_{reference}.svg"))
            plt.close()
        
    # # Create summary plots of p-values and log2FC
    #     if not df_res.empty:
    #                 fig, ax = plt.subplots(figsize=(10, 6))
    #                 for method in df_res['Method'].unique():
    #                     method_data = df_res[df_res['Method'] == method]
    #                     ax.plot(method_data['Cohort size'], -np.log10(method_data['pvalues'].astype(float)), 
    #                            marker='o', label=method, c=PALETTE[method])
                    
    #                 ax.axhline(-np.log10(0.05), color='red', linestyle='--', 
    #                           label='p=0.05')
    #                 ax.set_xlabel('Cohort size')
    #                 ax.set_ylabel('-log10(p-value)')
    #                 ax.set_title(f'{model} - {met} - Statistical significance')
    #                 ax.legend()
    #                 plt.tight_layout()
    #                 plt.savefig(os.path.join(outdir, f"{savename}_{model}_{met}_pvalues_summary.svg"))
    #                 plt.close()

        fig, ax = plt.subplots(figsize=(10, 6))

        for method in df_res['Method'].unique():
                method_data = df_res[df_res['Method'] == method]
            
                # marker size scaled by fold change
                # multiply by a factor so sizes are visually meaningful
                FC = method_data['log2FC']  
                sizes = -np.log10(method_data['pvalues'].astype(float))*50
                tpm = method_data['pvalues'].values.astype(float)
                mask = tpm>0.05
                sizes[mask] = 30
                
                ax.scatter(
                    method_data['Cohort size'],
                    FC,
                    s=sizes,
                    label=method,
                    color=PALETTE[method],
                    alpha=0.8,
                    edgecolor='black'
                )
            
            # significance line
        ax.axhline(0, color='grey', linestyle='--')

        ax.set_xlabel('Cohort size')
        ax.set_ylabel('Fold change')
        ax.set_title(f'{model} - {met} - Statistical significance')
        # ax.legend(title="Method")


        # --- LEGEND 1: METHODS (Colors) ---
        # We save this legend to a variable
        legend1 = ax.legend(title="Method", loc="upper left", bbox_to_anchor=(1.02, 1))
        # We must add this manually because calling ax.legend() again later will overwrite it
        ax.add_artist(legend1)
        
        # --- LEGEND 2: P-VALUES (Sizes) ---
        # 1. Define the p-values you want to show in the legend
        p_breaks = [0.05, 0.01, 0.001]
        
        # 2. Create the manual handles
        legend_handles = []
        for p in p_breaks:
            # Apply EXACTLY the same logic as the loop
            s_area = -np.log10(p) * 50 
            
            # Matplotlib Line2D uses 'markersize' (diameter), while scatter uses 's' (area).
            # We must take the sqrt of the area to get the diameter.
            marker_diameter = np.sqrt(s_area)
            
            handle = mlines.Line2D(
                [], [], 
                color='white',          # Hide the line
                marker='o',             # Circle marker
                markerfacecolor='gray', # Neutral color
                markeredgecolor='black',
                markersize=marker_diameter, 
                label=f'p < {p}'
            )
            legend_handles.append(handle)
        
        # Optional: Add the "Not Significant" marker size (fixed at 30)
        # sqrt(30) is approx 5.47
        legend_handles.append(mlines.Line2D([], [], color='white', marker='o', markerfacecolor='gray', 
                                            markeredgecolor='black', markersize=np.sqrt(30), label='p > 0.05'))
        
        # 3. Add the second legend to the plot
        ax.legend(handles=legend_handles, title="Significance", loc="upper left", bbox_to_anchor=(1.02, 0.6))
        plt.tight_layout()
        
        plt.savefig(os.path.join(outdir, f"{savename}_{model}_{met}_pvalues_summary2.svg"))
        plt.close()

    
    print(f"Plots saved to {outdir}")



def load_and_learning_curves(root_directory, disease_filter, target_folders, 
                 savename=None, 
                stanford=False,
                 with_ehr=False,
                min_sample=50,
                             
                 outdir=None):
    # Create output directory if not exists
    if outdir is None:
        outdir = os.path.join("figures", savename)
    os.makedirs(outdir, exist_ok=True)
    
    # Load and process data
    data_dict = load_data(root_directory, disease_filter, 
                          target_folders,
                          stanford=stanford,
                          with_ehr=with_ehr)
    
    # Apply minimum sample filters
    filter_samples = {'mlp': min_sample, 'xgboost': min_sample, 'en': min_sample}
    
    # Generate learning curve plots
    results = plot_learning_curves(
        data_dict, 
        outdir,
        metrics_config, 
        method_groups,
        filter_samples=filter_samples
    )
    return outdir, data_dict, results



def calculate_global_pvalue(df_res):
    """
    Reports one 'global' significance summary per (ML model, method comparison),
    using the disease-paired, BH-corrected p-value already computed inside
    plot_aulc_comparison() at the largest cohort-size threshold (i.e. the AULC
    integrated over the full evaluated range, matching the manuscript's
    minimum-50/maximum-500 cohort-size window).

    Changed 2026-08-25: this used to
    re-test df_res['log2FC'] (one row per iteration/cohort-size threshold) against
    0 with wilcoxon()/ttest_1samp(), treating iteration-level rows as independent
    samples. They are not independent -- each iteration's log2FC is a cross-disease
    mean ratio computed over an overlapping, nested cohort-size range (e.g. the
    "up to 150" and "up to 200" rows share almost all their diseases and samples),
    so pooling them inflated the apparent sample size and produced p-values with no
    statistical meaning. df_res['pvalues'] already holds the CORRECT, per-iteration
    Wilcoxon-signed-rank-across-diseases (holm-corrected) p-value computed a few
    lines above in plot_aulc_comparison(); this function now just surfaces that
    value at the final iteration instead of recomputing a different, invalid one.
    """
    global_stats = []

    # Iterate through each ML model and Method comparison
    for model in df_res['ML model'].unique():
        for method in df_res['Method'].unique():
            # Filter the results for this specific comparison
            subset = df_res[(df_res['ML model'] == model) & (df_res['Method'] == method)]
            if subset.empty:
                continue
            # Use the row at the largest cohort-size threshold: this is the
            # disease-paired test over the fullest AULC integration window,
            # already computed correctly upstream (one p-value per disease-level
            # Wilcoxon test, BH-corrected across methods -- see plot_aulc_comparison).
            final_row = subset.loc[subset['Cohort size'].idxmax()]

            global_stats.append({
                'ML Model': model,
                'Comparison': method,
                'Cohort size (AULC window)': final_row['Cohort size'],
                'Log2FC (at full window)': final_row['log2FC'],
                'Disease-paired P-value (Wilcoxon, BH-corrected)': final_row['pvalues'],
                'Interpretation': "Significant" if final_row['pvalues'] < 0.05 else "Not Significant"
            })

    return pd.DataFrame(global_stats)
def plot_aulc_comparison(df, met, outdir,savename, metrics="smoothed",
                         list_compare = [
                                    "Uniform",
                                    "PSM-SELECTA)", "PSM-Uniform", "Coreset",
                                    "Entropy", "Badge"],
                         reference="SELECTA",
                         iterations_range=range(100, 501, 50),
                         min_samples=50):
    """
    Calculate and plot the Area Under Learning Curve (AULC) comparison.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing columns: method, Disease, Number of samples, and the metric column.
    met : str
        The name of the metric to compute AULC for (e.g., "normalized AUPRC", "AUROC").
    outdir : str
        Directory to save output figures.
    metrics : str, default="smoothed"
        The column name in df containing the values to integrate (y-axis of learning curve).
    list_compare : list of str
        List of method names to compare against "SELECTA-SELECTA".
    iterations_range : range or list
        Sequence of maximum cohort sizes to iterate over.
    min_samples : int, default=40
        Minimum number of samples to include in the AULC calculation.
    """
    
    # Create a DataFrame to store statistical results
    df_res = pd.DataFrame(columns=["Cohort size", "pvalues", "log2FC", "Metrics", "Method","ML model"])
    

    for model in df['ml_model'].unique():
        # Iterate over different maximum cohort sizes (iterations)
        for iteration in iterations_range:
            tot = pd.DataFrame(columns=["method", "disease", "AULC", "Normalized AULC"])
            
            # Group data by method and disease to calculate AULC for each curve
            methods = df['method'].unique()
            diseases = df['Disease'].unique()
            
            for it in methods:
                for dis in diseases:
                    # Filter data for specific method, disease, and sample range
                    dft = df[(df['method'] == it) & (df['Disease'] == dis)&(df["ml_model"]==model)]
                    dft = dft[(dft["Number of samples"] > min_samples) & 
                              (dft["Number of samples"] <= iteration)]
                    
                    x = dft["Number of samples"].values
                    y = dft[metrics].values
                    
                    # Only calculate if we have data points
                    if len(x) > 0:
                        try:
                            # Assuming get_aulc is defined globally or imported
                            aulc, norm_aulc = get_aulc(x, y)
                            tot.loc[len(tot), :] = [it, dis, aulc, norm_aulc]
                        except NameError:
                            print("Error: get_aulc function is not defined.")
                            return
    
            # Skip if no data was collected
            if tot.empty:
                continue
    
            # Create pivot table for statistical comparison (One row per disease)
            # We use "Normalized AULC" as the value to compare
            toplot2 = pd.pivot_table(data=tot, index=["disease"], 
                                     columns=["method"], 
                                     values="Normalized AULC").reset_index()
            
            # Sort by reference performance for consistent visualization
            if reference in toplot2.columns:
                toplot2 = toplot2.sort_values(reference).reset_index(drop=True)
            
            # --- Statistical Testing ---
            all_ps = []
            valid_comparisons = []
            
            # Check which methods from list_compare are actually in the data
            for md in list_compare:
                if md in toplot2.columns and reference in toplot2.columns:
                    try:
                        # Wilcoxon signed-rank test (paired samples by disease)
                        _, p_tmp = wilcoxon(toplot2[reference].tolist(), 
                                            toplot2[md].tolist())
                        all_ps.append(p_tmp)
                        valid_comparisons.append(md)
                    except Exception as e:
                        print(f"Skipping comparison for {md}: {e}")
    
            # Correction for multiple testing
            if all_ps:
                _, pvals, _, _ = statsmodels.stats.multitest.multipletests(all_ps, method='fdr_bh')
                
                # Log results to df_res
                for ix, md in enumerate(valid_comparisons):
                    # Log2 Fold Change calculation
                    mean_reference = toplot2[reference].mean()
                    mean_compare = toplot2[md].mean()
                    FC = np.log2(mean_reference / mean_compare)
                    
                    df_res.loc[len(df_res), :] = [iteration, pvals[ix], FC, met, f"vs {md}",model]
    
            # --- Plotting ---
            # Melt for seaborn boxplot format
            cols_to_keep = [reference] + valid_comparisons
            tmp = toplot2.melt(id_vars=['disease'], value_vars=cols_to_keep)
            tmp["value"] = tmp["value"].astype(float)
            if tmp.method.nunique()>1:
                fig, ax = plt.subplots(figsize=(4, 4))
                
                sns.boxplot(data=tmp, ax=ax, y="method", x="value", hue="method", 
                            palette=PALETTE if PALETTE else None)
                
                # Configure Annotator
                pairs = [(reference, md) for md in valid_comparisons]
                
        
                annotator = Annotator(ax=ax, pairs=pairs, data=tmp, y="method", x="value", orient='h')
                annotator.configure(test='Wilcoxon', text_format='star', loc='inside', 
                                    hide_non_significant=False, 
                                    comparisons_correction='fdr_bh')
                annotator.apply_and_annotate()
        
        
                ax.set_xlabel(f"Mean Normalized AULC ({met})")
                ax.set_title(f"(Cohort size up to: {iteration})")
                
                # Save figure
                save_path = os.path.join(outdir, f"aulc_{savename}_{model}_{met}_{iteration}.svg")
                plt.savefig(save_path, bbox_inches='tight')
                plt.close()
                fig, ax = plt.subplots(figsize=(4, 4))
                
                sns.barplot(data=tmp, ax=ax, y="method", x="value", hue="method", 
                            palette=PALETTE if PALETTE else None)
                
                # Configure Annotator
                pairs = [(reference, md) for md in valid_comparisons]
                
        
                annotator = Annotator(ax=ax, pairs=pairs, data=tmp, y="method", x="value", orient='h')
                annotator.configure(test='Wilcoxon', text_format='star', loc='inside', 
                                    hide_non_significant=True, 
                                    comparisons_correction='fdr_bh')
                annotator.apply_and_annotate()
        
        
                ax.set_xlabel(f"Mean Normalized AULC ({met})")
                ax.set_title(f"(Cohort size up to: {iteration})")
                
                # Save figure
                save_path = os.path.join(outdir, f"barplot_aulc_{savename}_{model}_{met}_{iteration}_{reference}.svg")
                plt.savefig(save_path, bbox_inches='tight')
                plt.close()

                # ---- Plot fold-change (log2FC) across iterations ----
     
        if not df_res.empty:
            fig, axes = plt.subplots(1,3,figsize=(12,4), sharex=True,sharey=True)
            for ii,model in enumerate(df['ml_model'].unique()):
                
               
                for md in df_res["Method"].unique():
                    subset = df_res[(df_res["Method"] == md) & (df_res["ML model"] == model)]
                    axes[ii].plot(subset["Cohort size"], subset["log2FC"], label=md, c=PALETTE[md], marker="o")
            
                axes[ii].axhline(0, color="black", linestyle="--")
                axes[ii].set_title(model)
            axes[1].set_ylabel(f"Log2FC ({reference} / X)")
            axes[0].set_xlabel("Cohort size")
            # plt.title(f"Fold change over iterations ({met})")
            plt.legend()
            save_path = os.path.join(outdir, f"log2FC_curve_{savename}_{met}_{reference}.svg")
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
    df_p = calculate_global_pvalue(df_res)
    df_p.to_csv(os.path.join(outdir, f"log2FC_curve_{savename}_{met}_{reference}.csv"))
    return df_res
    
def plot_other_figures(outdir, data_dict,results):
    """
    Main function to run all analyses
    """
    # Remap legacy method names stored in pkl files to current display names.
    # pkl files were saved when "Random" was the label; code now uses "Uniform".
    legacy_rename = {
        "Random":         "Uniform",
        "PSM (Random)":   "PSM-Uniform",
        "PSM (SELECTA)":  "PSM-SELECTA",
        "SELECTA-Random": "SELECTA-Uniform",
        "Random-SELECTA": "Uniform-SELECTA",
    }
    for df in data_dict.values():
        if "method" in df.columns:
            df["method"] = df["method"].replace(legacy_rename)
    for df in results.values():
        if "method" in df.columns:
            df["method"] = df["method"].replace(legacy_rename)

    # Generate analysis plots for each metric
    for metric_name in ["AUROC",'normalized-AUPRC']:
        # We want to plot SELECTA vs random for all models
        comparison_method = "SELECTA"
        baseline_method = "Uniform"
        
        
        # --- COMBINED MODEL PLOTS ---
        # Create plots that show all models on one plot for SELECTA vs random
        
        # For final performance improvement - all models in one plot
        # Combine results from all models
        combined_results = []
        for model_name in ['mlp', 'xgboost', 'en']:
            result_key = (model_name, metric_name, 
                         'standard' if model_name == 'mlp' else 'standard', 
                         10)
            if result_key in results:
                # Add model data to combined results
                combined_results.append(results[result_key])

        df_comb = pd.concat(combined_results)

        # Gains need the per-fold curves (SD across folds); results hold fold-averaged curves only.
        df_folds = pd.concat([d.assign(ml_model=k) for k, d in data_dict.items() if len(d)])
        plot_mean_performance(df_folds, metric_name, outdir, savename="")
        # Cohort-size reduction is reported at equal AUROC only.
        if metric_name == "AUROC":
            plot_cohort_reduction_for_same_performance(df_comb, metric_name, outdir, savename="")
            plot_sample_size_max_benefit_bar(df_comb, metric_name, outdir, savename="")
            plot_cohort_reduction(df_comb, metric_name, outdir, savename="")
        plot_statistical_comparison(df_comb,metric_name, outdir, savename="")
        # Inference on the raw (unsmoothed) fold-averaged curves, as stated in Methods;
        # the EWMA-smoothed column is for display only.
        plot_aulc_comparison(df_comb, metric_name, outdir, savename="",metrics=metric_name,
                         list_compare=[
                             "Uniform",
                             "Coreset",
                             "Entropy",
                             "PSM-SELECTA",
                             "PSM-Uniform",
                             "Badge"
                         ],
                         iterations_range=range(100, 501, 50),
                         min_samples=50)


        df_comb=pd.concat([
        data_dict['mlp'],
        data_dict['xgboost'],
        data_dict['en']
    ])
        # Analyze learning rates for each metric
       
        learning_rates = compute_and_plot_learning_rate(
                df=df_comb, 
                metric=metric_name,
                outdir=outdir,
                savename=f"learning_rate_{metric_name}",
                window_size=20,
                max_sample_size=250,
            )
        combined_results = []
        for model_name in ['mlp', 'xgboost', 'en']:
            result_key = (model_name, metric_name, 
                         'asymmetric', 
                         10)
            if result_key in results:
                # Add model data to combined results
                combined_results.append(results[result_key])
    
        df_comb = pd.concat(combined_results) 
        if df_comb.method.nunique()>0:
            plot_mean_performance(df_comb, metric_name, outdir, savename="asymmetric")
            plot_cohort_reduction(df_comb, metric_name, outdir, savename="asymmetric")
            # import ipdb; ipdb.set_trace()
            plot_statistical_comparison(df_comb,
                                    metric_name,
                                    outdir,
                                     list_compare=[
                             "SELECTA",
                             "Uniform-SELECTA",
                             "SELECTA-Uniform",
                         ],
                        reference="Uniform",
                                    savename="asymmetric")
            plot_aulc_comparison(df_comb, metric_name, outdir,"asymmetric", metrics="smoothed",
                         list_compare=[
                             "SELECTA",
                             "Uniform-SELECTA",
                             "SELECTA-Uniform",
                         ],
                        reference="Uniform",
                         iterations_range=range(100, 501, 50),
                         min_samples=50)

        
    return results, data_dict
    

