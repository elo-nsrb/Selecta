import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import glob
from statannotations.Annotator import Annotator
import yaml

#462255FF, #FF8811FF, #9DD9D2FF, #046E8FFF, #D44D5CFF

# PALETTE={
#          'coreset-coreset':"#006c67",
#          "entropy-entropy":"#462255FF", #"#355070", #3b429f", #705d56", #354f52", #156064", #694a38", #c0d8e0",
#          # "Diversity-Diversity":"#d1345b", #a29f15", #EBB00C",
#        "SELECTA-SELECTA":"#d1345b", #a29f15", #EBB00C",
#      "SELECTA":"#d1345b", #a29f15", #EBB00C",
#          # "Diversity-random":"#9197ae", #0f7173",
#     "SELECTA-random":"#9197ae", #0f7173",
#     # "Diversity-PSM":"#FFCBDD", #706C61", #bbd686",#FF8811FF",
#      "SELECTA-PSM":"#FFCBDD", #706C61", #bbd686",#FF8811FF",
#      "random-PSM":"#a39a92", #706C61", #487C50",
#          # "random-Diversity":"#273043",
#       "random-SELECTA":"#ffbf46", #273043",
#          'badge-badge':"#9DD9D2FF", #af9164", #77ba99", 
#     "random-random":"black"
#         }


PALETTE = {
    "SELECTA-SELECTA": "#77202E", #d1345b",   # vivid crimson, your signature
    "SELECTA": "#77202E", #d1345b",

    "random-random": "#333333",     # dark neutral gray
    "Uniform": "#333333",     # dark neutral gray

    "random-SELECTA": "#70789B", #999999",    # mid-gray, pairs nicely with SELECTA
 "Uniform-SELECTA": "#70789B", #999999",
    "coreset-coreset": "#006c67",   # calm teal
     "Coreset": "#006c67",   # calm teal
    "entropy-entropy": "#C66E52", #435663", #2B2E43", ##462255",   # deep blue
    "Entropy": "#C66E52", #,435663", #2B2E43", ##462255",   # deep blue
    "badge-badge": "#4FB0C6",       # aqua, softer than teal
    "Badge": "#4FB0C6",
    "SELECTA-random": "#b5b5b5",    # lighter gray (to stay in uniform family)
    "SELECTA-Uniform": "#b5b5b5",
    "SELECTA-PSM": "#CFBB7B", #f49ac2",       # pastel yellow (visible, but lighter than SELECTA)
    "PSM (SELECTA)": "#CFBB7B", #f49ac2",
    "PSM-SELECTA": "#CFBB7B", #f49ac2",
    "random-PSM": "#7a7979",        # slate gray
    "PSM (Uniform)": "#7a7979",
    "PSM-Uniform": "#7a7979",
}

method_mapping = {"SELECTA-SELECTA":"SELECTA","random-random":"Uniform",
                  "coreset-coreset":"Coreset","entropy-entropy":"Entropy",
                  "badge-badge":"Badge",
                  "PSM (SELECTA)":"PSM-SELECTA",
                  "PSM (Uniform)":"PSM-Uniform",
                  "SELECTA-PSM":"PSM-SELECTA",
                  "random-PSM":"PSM-Uniform",
                 "SELECTA-random":"SELECTA-Uniform",
                  "random-SELECTA":"Uniform-SELECTA"
                 }

file_disease_mapping = {


             'test_lupus':"Lupus",
 'test_pancreatic_cancer':"Pancreatic cancer",
    'test_celiac_disease':"Celiac disease",

     'test_brain_cancer':'Brain cancer and other CNS',
'test_Multiple_sclerosis':'Multiple sclerosis',
 'test_Schizophrenia':'Schizophrenia',
'test_ovarian_cancer':"Ovarian cancer",
     'test_hypertension':'Hypertension',
    'test_atrial_fibrillation':"Atrial fibrillation",
 'test_asthma':"Asthma",
 'test_epilepsy':"Epilepsy",
    'test_stomach_cancer':'Stomach cancer',
'test_delirium':"Delirium",
    'test_colorectal_cancer':'Colorectal cancer',
    'test_leukemia': 'Leukemia',
    'test_all_dementia': 'AD - other dementias',
    'test_all_PD': 'PD - other parkinsonism',
    'test_diabetes': 'Type-2 Diabetes',
    'test_AD': 'Alzheimer’s disease',
    'test_all_stroke': 'Stroke',
    'test_vascular_dementia':"Vascular dementia",
    "test_pancreatic_cancer":"Pancreatic cancer",
    'test_all_strokes': 'Stroke',
    'test_non_hodgkin_lymphoma': 'Non-Hodgkin lymphoma',
    'test_non_hodgkins_lymphoma': 'Non-Hodgkin lymphoma',
    "test_breast_cancer_filter": 'Breast cancer',
    "test_prostate_cancer_filter": 'Prostate cancer',
        "test_breast_cancer_filter_ok": 'Breast cancer (Sex-specific)',
    "test_prostate_cancer_filter_ok": 'Prostate cancer (Sex-specific)',
        "test_breast_cancer": 'Breast cancer',
    "test_prostate_cancer": 'Prostate cancer',
    'test_all_heart_disease':'All ischemic heart disease',
    'test_cerebrovascular_disease':'Cerebrovascular diseases',
    'test_cerebrovascular_diseases':'Cerebrovascular diseases',
    'test_esophageal_cancer':'Esophageal cancer',
    'test_rheumatoid_arthritis':'Rheumatoid arthritis',
    'test_osteoporosis':'Osteoporosis',
    "test_osteoarthritis": "Osteoarthritis",
    "test_chronic_kidney_disease":"CKD",
     "test_chronic_liver_disease":"CLD",
    "test_chronic_liver":"CLD",
    "test_cancer":"Cancer",
    "test_lung_cancer":"Lung cancer",
    'test_type_I_diabetes': 'Type-I Diabetes',
    "test_depressive_episode":"Depressive episode",
    
    'test_COPD': 'COPD',

"test_other_RD_MOM":"Respiratory Diseases",
    "test_Jaundice_MOM" : "Jaundice",
    "test_RDS_MOM" : "RDS",
    "test_atelectasis_MOM":"Atelectasis",
    "test_PDA_MOM":"PDA",
    "test_Candidiasis_MOM":"Candidiasis",
    "test_Dysrhythmia_MOM":"Dysrhythmia",
    "test_other_GI_MOM":"Gastrointestinal Diseases"
}

def load_config(config_file_path):
    # load config file
    with open(config_file_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)

    return config

def get_aulc(X,Y):
    # Calculate AULC using trapezoidal rule
    aulc = np.trapezoid(Y, X)
    
    # Normalize AULC by the range of X to get a value between 0 and 1 (optional)
    max_X = X.max() - X.min()
    normalized_aulc = aulc / max_X
    
    # Output results
    # print(f"Area Under the Learning Curve (AULC): {aulc}")
    # print(f"Normalized AULC: {normalized_aulc}")
    return aulc, normalized_aulc
    
def find_folders_with_subfolder(root_dir, target_folder_name):
    matching_folders = []
    for dirname in os.listdir(root_dir):
        dir_ = os.path.join(root_dir, dirname)
        if target_folder_name in os.listdir(dir_):
            matching_folders.append(dir_)
    return matching_folders
    
def get_last_version_folder(parent_directory):
    # List all items in the directory
    items = os.listdir(parent_directory)
    
    # Filter items that match the pattern 'version_XX'
    version_folders = [item for item in items if item.startswith("version_") and item[8:].isdigit()]
    
    if not version_folders:
        return None  # Return None if no matching folders are found

    # Extract the numeric part and find the maximum version
    version_numbers = [int(item[8:]) for item in version_folders]
    max_version = max(version_numbers)
    
    # Return the folder with the maximum version
    return max_version
