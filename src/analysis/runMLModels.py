import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # src/
from exp import *
import pathlib
from dataset import *
from model import *
from pytorch_lightning.callbacks import LearningRateMonitor, EarlyStopping, ModelCheckpoint
import pytorch_lightning.callbacks as pl
from strategy import *
import os
import pandas as pd
from collections import OrderedDict
import yaml
import json
from sklearn.linear_model import LogisticRegression
from utils import *
import time
import shutil
import pprint
from sklearn.metrics import f1_score, average_precision_score
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, auc
from xgboost import XGBClassifier, XGBRegressor

from collections import Counter
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from dataset.tabprocessor import MeanMedianImputer
import random
import copy
import shap
import seaborn as sns
from utils import *



def train_en_model(X_train, Y_train, X_test, Y_test, seed=0):
 

    X_train.loc[:, X_train.isna().all()] = 0
    X_test.loc[:, X_test.isna().all()] = 0
    imp = MeanMedianImputer()
    X_train = imp.fit_transform(X_train)
    X_test = imp.transform(X_test)

    clf = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5,
                                max_iter=1000, random_state=0)
    clf.fit(X_train, Y_train)
    y_pred = clf.predict(X_test)
    y_pred_prob = clf.predict_proba(X_test)

    fpr, tpr, _ = roc_curve(Y_test, y_pred_prob[:,1])
    roc_auc = roc_auc_score(Y_test, y_pred_prob[:,1])
    precision, recall, _ = precision_recall_curve(Y_test, y_pred_prob[:,1])
    auprc = auc(recall, precision)
    return roc_auc, auprc, clf, y_pred_prob[:,1]


def train_xgboost_model(X_train, Y_train, X_test, Y_test, seed=0):

    imp = MeanMedianImputer()
    X_train = imp.fit_transform(X_train)
    X_test = imp.transform(X_test)
    clf = XGBClassifier(n_estimators=200, max_depth=5,random_state=seed)
    clf.fit(X_train, Y_train)
    y_pred = clf.predict(X_test)
    y_pred_prob = clf.predict_proba(X_test)

    fpr, tpr, _ = roc_curve(Y_test, y_pred_prob[:,1])
    roc_auc = roc_auc_score(Y_test, y_pred_prob[:,1])
    precision, recall, _ = precision_recall_curve(Y_test, y_pred_prob[:,1])
    auprc = auc(recall, precision)
    return roc_auc, auprc, clf, y_pred_prob[:,1]
    
def run_en(file,prot_cols, 
              model_dir,
           parent_dir,
           with_ehr=False, round=249, 
        
           state=0):

    dico_std = {}
    dico_mean = {}
    dico_X = {}
    df_results = pd.DataFrame(columns=["round", "Disease","Method", "Number of samples", "AUROC",
                                                   "AUPRC", "Prevalence",
                                                   "fold", "seed"])
    df_all_test =[]

    df_mean = pd.DataFrame(columns = ["Disease","Fold", "Method"] + prot_cols)

    df_std = pd.DataFrame(columns = ["Disease","Fold", "Method"] + prot_cols)    
    if os.path.exists(parent_dir):
        config = load_config(os.path.join(model_dir, "config.yml"))
        config["model_dir"] = model_dir
        #config = parse_args()
        savedir = os.path.join(config["model_dir"],"save_dir")
        if not os.path.exists(savedir):
            os.mkdir(savedir)
        config["save_dir"] = savedir
        query_budget = config["query_budget"]
        seed = 1 #config['manual_seed']
 

        random.seed(seed)
        model = "Diversity"
        model_r = "random"
        for fold in range(5):
            print(fold)
            dataset_name = config['dataset_params']["dataset_name"]
            person_id_col=config["dataset_params"]["person_id"]
            task = pd.read_csv(config["dataset_params"]["task_csv"])
            task_col = config["dataset_params"]["task_cols"]
            print(task_col)
            all_task = task.drop(person_id_col,axis=1).columns.tolist()
            task_ind = all_task.index(task_col)
            task = task[[person_id_col,
                         task_col]]
            task = task[task[task_col]!="remove"]
            valid_id = task[person_id_col].unique().tolist()
            current_ehr_with_proteomics = pd.read_parquet(config["dataset_params"]["ehr_csv"])
            current_ehr_with_proteomics = current_ehr_with_proteomics[current_ehr_with_proteomics[person_id_col].isin(valid_id)]
            current_prot = pd.read_parquet(config["dataset_params"]["omics_csv"])
            current_prot = current_prot[current_prot[person_id_col].isin(valid_id)]

            #use EHR withour proteomics
            if "metadata_csv" in config["dataset_params"].keys():
                metadata = pd.read_parquet(config["dataset_params"]["metadata_csv"])
                if "criteria" in config["dataset_params"].keys():
                    criteria = config["dataset_params"]["criteria"]
                    metadata = filter_dataframe(metadata, criteria)
                    valid_id = metadata[person_id_col].unique().tolist()
                    print(len(valid_id))

            current_ehr_with_proteomics = current_ehr_with_proteomics[current_ehr_with_proteomics[person_id_col].isin(valid_id)]
            current_prot = current_prot[current_prot[person_id_col].isin(valid_id)]

            current_ehr_with_proteomics = current_ehr_with_proteomics.merge(task, on=person_id_col, how="left")
            current_prot = current_prot.merge(task, on=person_id_col, how="left")

            fold_col = "fold"+str(fold)
            split_csv  = pd.read_csv(config["dataset_params"]["split_csv"])
            split_ = split_csv[[person_id_col,fold_col]]
            state_id = split_[split_[fold_col]!="test"][person_id_col].unique().tolist()
            ehr_train = current_ehr_with_proteomics[current_ehr_with_proteomics[person_id_col].isin(state_id)]#.dropna()
            state_id_test = split_[split_[fold_col]=="test"][person_id_col].unique().tolist()
            ehr_test = current_ehr_with_proteomics[current_ehr_with_proteomics[person_id_col].isin(state_id_test)]#.dropna()

            df_test = current_prot[current_prot[person_id_col].isin(state_id_test)]
            if with_ehr:
                df_test = df_test.merge(ehr_test.drop(task_col, axis=1), on=person_id_col, how="left")
            print(f"Length test set is {len(df_test)}")
            X_test = df_test.drop([task_col, person_id_col], axis=1)
            Y_test = df_test[task_col].astype(int).values
            prevalence = len(Y_test[Y_test==1])/len(Y_test)
            ehr_train_control = ehr_train[ehr_train[task_col].astype(str)=="0"]
            ehr_train_case = ehr_train[ehr_train[task_col].astype(str)=="1"]
       
            #print(round)
            # if file in ["test_depressive_episode","test_prostate_cancer","test_breast_cancer"]:
            p_model_d = os.path.join(parent_dir, f"ehrproteomics-{model}-{model}-{fold}-2")
                                         # f"version_{round}")
            if not os.path.exists(p_model_d):
                p_model_d = os.path.join(parent_dir, f"ehrproteomics-{model}-{model}-{fold}-{seed}")
                                         # f"version_{round}")
            # if file in ["test_depressive_episode", "test_chronic_kidney_disease","test_prostate_cancer","test_breast_cancer"]:
            p_model_r = os.path.join(parent_dir, f"ehrproteomics-{model_r}-{model_r}-{fold}-2")
                                         # f"version_{round}")
            if not os.path.exists(p_model_r):
                p_model_r = os.path.join(parent_dir, f"ehrproteomics-{model_r}-{model_r}-{fold}-{seed}")
                                         # f"version_{round}")
            version_folders = [f for f in os.listdir(p_model_d) if f.startswith("version_")]
            version_folders.sort(key=lambda x: int(x.split('_')[1]))
            latest_version_d = version_folders[-1]
            
            version_folders = [f for f in os.listdir(p_model_r) if f.startswith("version_")]
            version_folders.sort(key=lambda x: int(x.split('_')[1]))
            latest_version_r = version_folders[-1]

            latest_version = [latest_version_d,latest_version_r]
            latest_version.sort(key=lambda x: int(x.split('_')[1]))
            latest_version = latest_version[-1]
            round = int(latest_version.split("_")[-1])
            
            if round >249:
                round = 249
                latest_version = "version_249"
            
            parent_path_d = os.path.join(p_model_d, latest_version)
            parent_path_r = os.path.join(p_model_r, latest_version)
            logging_root_dir = pathlib.Path(config["save_dir"])
            print(parent_path_d)
            if os.path.exists(parent_path_d):
                with open(os.path.join(parent_path_d, 'label.txt'), 'r') as ff:
                    selected_d = [line.strip() for line in ff]
                    assert len(selected_d) == config["query_budget"]*round + config["initial_query_budget"]
                if os.path.exists(parent_path_r):
                    with open(os.path.join(parent_path_r, 'label.txt'), 'r') as ff:
                        selected_r = [line.strip() for line in ff]
                        assert len(selected_r) == config["query_budget"]*round + config["initial_query_budget"]

                    df_tr = current_prot[current_prot[person_id_col].astype(str).isin(selected_d)]
                    if with_ehr:
                        df_tr = df_tr.merge(ehr_train.drop(task_col, axis=1), on=person_id_col, how="left")
                    assert len(selected_d) == len(df_tr)
                    if len(df_tr)>0:
                        # shap_vals = []
                        X_tr = df_tr.drop([task_col, person_id_col], axis=1)
                        Y_tr = df_tr[task_col].astype(int).values

    
                        auroc, auprc, mdl, y_prob_1_d = train_en_model(X_tr, Y_tr,X_test, Y_test, state)

                        df_results.loc[len(df_results),:] = [latest_version, task_col, "SELECTA",
                                                                 len(selected_d), auroc, auprc, prevalence,
                                                                   fold_col, state]


                        coef = mdl.coef_.flatten()
                  
                        shap_mean_1 = coef
                        print(shap_mean_1.shape)
                        shap_var_1 = np.zeros_like(coef)  # optional: can use bootstrap if you want std
                        
                        if with_ehr:
                            s_m1 = shap_mean_1[:-768]
                            s_v1 = shap_var_1[:-768]
                        else:
                            s_m1 = shap_mean_1
                            s_v1 = shap_var_1

                        df_mean.loc[len(df_mean),:] = [task_col, fold, "SELECTA"] +  s_m1.flatten().tolist()
                        df_std.loc[len(df_std),:] = [task_col, fold, "SELECTA"] +  s_v1.flatten().tolist()
                        
                        dico_std["SELECTA-%s"%str(fold)] = shap_var_1
                        dico_mean["SELECTA-%s"%str(fold)] = shap_mean_1
                        dico_X["SELECTA-%s"%str(fold)] = X_tr.columns
                    df_tr = current_prot[current_prot[person_id_col].astype(str).isin(selected_r)]
                    assert len(selected_d) == len(df_tr)
                    if with_ehr:
                        df_tr = df_tr.merge(ehr_train.drop(task_col, axis=1), on=person_id_col, how="left")
                    if len(df_tr)>0:
                 
                        X_tr = df_tr.drop([task_col, person_id_col], axis=1)
                        Y_tr = df_tr[task_col].astype(int).values
                        # for state in range(0,1):
                            
                        auroc, auprc, mdl, y_prob_1_r = train_en_model(X_tr, Y_tr,X_test, Y_test, state)

                        df_results.loc[len(df_results),:] = [latest_version, task_col, "Random",
                                                         len(selected_r), auroc, auprc, prevalence,
                                                               fold_col, state]

                        coef = mdl.coef_.flatten()
                        shap_mean_2 = coef
                      
                        shap_var_2 = np.zeros_like(coef)  # optional: can use bootstrap if you want std
                        
                        if with_ehr:
                            s_m2 = shap_mean_2[:-768]
                            s_v2 = shap_var_2[:-768]
                        else:
                            s_m2 = shap_mean_2
                            s_v2 = shap_var_2
                            
                        dico_std["Random-%s"%str(fold)] = shap_var_2
                        dico_mean["Random-%s"%str(fold)] = shap_mean_2
                        dico_X["Random-%s"%str(fold)] = X_tr.columns
                        
                        df_mean.loc[len(df_mean),:] = [task_col, fold, "Random"] +  s_m2.tolist()
                        df_std.loc[len(df_std),:] = [task_col, fold, "Random"] +  s_v2.tolist()
                        
                        
                        chosen_d =ehr_test[["person_id"]].merge(task, on="person_id")
                        chosen_d["risk SELECTA"] = y_prob_1_d.tolist()
                        chosen_d["risk Random"] = y_prob_1_r.tolist()
                        chosen_d["fold"] =fold                      
                        chosen_d["version"] =latest_version
    
                        df_all_test.append(chosen_d)
    dd = pd.concat(df_all_test)
    return dico_std, dico_mean, dico_X, df_results, dd, df_mean, df_std


def run_xgboost(file,prot_cols,
                    model_dir,
           parent_dir,
                with_ehr=False, round=249, state=0):

    dico_std = {}
    dico_mean = {}
    dico_median = {}
    dico_X = {}
    df_results = pd.DataFrame(columns=["round", "Disease","Method", "Number of samples", "AUROC",
                                                   "AUPRC", "Prevalence",
                                                   "fold", "seed"])
    df_all_test =[]

    df_mean = pd.DataFrame(columns = ["Disease","Fold", "Method"] + prot_cols)
    df_median = pd.DataFrame(columns = ["Disease","Fold", "Method"] + prot_cols)
    df_std = pd.DataFrame(columns = ["Disease","Fold", "Method"] + prot_cols)    
    if os.path.exists(parent_dir):
        config = load_config(os.path.join(model_dir, "config.yml"))
        config["model_dir"] = model_dir
        #config = parse_args()
        savedir = os.path.join(config["model_dir"],"save_dir")
        if not os.path.exists(savedir):
            os.mkdir(savedir)
        config["save_dir"] = savedir
        query_budget = config["query_budget"]
        seed = 1 #config['manual_seed']
 

        random.seed(seed)
        model = "Diversity"
        model_r = "random"
        for fold in range(5):
            print(fold)
            dataset_name = config['dataset_params']["dataset_name"]
            person_id_col=config["dataset_params"]["person_id"]
            task = pd.read_csv(config["dataset_params"]["task_csv"])
            task_col = config["dataset_params"]["task_cols"]
            print(task_col)
            all_task = task.drop(person_id_col,axis=1).columns.tolist()
            task_ind = all_task.index(task_col)
            task = task[[person_id_col,
                         task_col]]
            task = task[task[task_col]!="remove"]
            valid_id = task[person_id_col].unique().tolist()
            current_ehr_with_proteomics = pd.read_parquet(config["dataset_params"]["ehr_csv"])
            current_ehr_with_proteomics = current_ehr_with_proteomics[current_ehr_with_proteomics[person_id_col].isin(valid_id)]
            current_prot = pd.read_parquet(config["dataset_params"]["omics_csv"])
            current_prot = current_prot[current_prot[person_id_col].isin(valid_id)]

            #use EHR withour proteomics
            if "metadata_csv" in config["dataset_params"].keys():
                metadata = pd.read_parquet(config["dataset_params"]["metadata_csv"])
                if "criteria" in config["dataset_params"].keys():
                    criteria = config["dataset_params"]["criteria"]
                    metadata = filter_dataframe(metadata, criteria)
                    valid_id = metadata[person_id_col].unique().tolist()
                    print(len(valid_id))

            current_ehr_with_proteomics = current_ehr_with_proteomics[current_ehr_with_proteomics[person_id_col].isin(valid_id)]
            current_prot = current_prot[current_prot[person_id_col].isin(valid_id)]

            current_ehr_with_proteomics = current_ehr_with_proteomics.merge(task, on=person_id_col, how="left")
            current_prot = current_prot.merge(task, on=person_id_col, how="left")

            fold_col = "fold"+str(fold)
            split_csv  = pd.read_csv(config["dataset_params"]["split_csv"])
            split_ = split_csv[[person_id_col,fold_col]]
            state_id = split_[split_[fold_col]!="test"][person_id_col].unique().tolist()
            ehr_train = current_ehr_with_proteomics[current_ehr_with_proteomics[person_id_col].isin(state_id)]#.dropna()
            state_id_test = split_[split_[fold_col]=="test"][person_id_col].unique().tolist()
            ehr_test = current_ehr_with_proteomics[current_ehr_with_proteomics[person_id_col].isin(state_id_test)]#.dropna()

            df_test = current_prot[current_prot[person_id_col].isin(state_id_test)]
            if with_ehr:
                df_test = df_test.merge(ehr_test.drop(task_col, axis=1), on=person_id_col, how="left")
            print(f"Length test set is {len(df_test)}")
            X_test = df_test.drop([task_col, person_id_col], axis=1)
            Y_test = df_test[task_col].astype(int).values
            prevalence = len(Y_test[Y_test==1])/len(Y_test)
            ehr_train_control = ehr_train[ehr_train[task_col].astype(str)=="0"]
            ehr_train_case = ehr_train[ehr_train[task_col].astype(str)=="1"]
       
            #print(round)
            # if file in ["test_depressive_episode","test_prostate_cancer","test_breast_cancer"]:
            p_model_d = os.path.join(parent_dir, f"ehrproteomics-{model}-{model}-{fold}-2")
                                         # f"version_{round}")
            if not os.path.exists(p_model_d):
                p_model_d = os.path.join(parent_dir, f"ehrproteomics-{model}-{model}-{fold}-{seed}")
                                         # f"version_{round}")
            # if file in ["test_depressive_episode", "test_chronic_kidney_disease","test_prostate_cancer","test_breast_cancer"]:
            p_model_r = os.path.join(parent_dir, f"ehrproteomics-{model_r}-{model_r}-{fold}-2")
                                         # f"version_{round}")
            if not os.path.exists(p_model_r):
                p_model_r = os.path.join(parent_dir, f"ehrproteomics-{model_r}-{model_r}-{fold}-{seed}")
                                         # f"version_{round}")
            version_folders = [f for f in os.listdir(p_model_d) if f.startswith("version_")]
            version_folders.sort(key=lambda x: int(x.split('_')[1]))
            latest_version_d = version_folders[-1]
            
            version_folders = [f for f in os.listdir(p_model_r) if f.startswith("version_")]
            version_folders.sort(key=lambda x: int(x.split('_')[1]))
            latest_version_r = version_folders[-1]

            latest_version = [latest_version_d,latest_version_r]
            latest_version.sort(key=lambda x: int(x.split('_')[1]))
            latest_version = latest_version[-1]
            round = int(latest_version.split("_")[-1])
            
            if round >249:
                round = 249
                latest_version = "version_249"
            
            parent_path_d = os.path.join(p_model_d, latest_version)
            parent_path_r = os.path.join(p_model_r, latest_version)
            logging_root_dir = pathlib.Path(config["save_dir"])
            print(parent_path_d)
            if os.path.exists(parent_path_d):
                with open(os.path.join(parent_path_d, 'label.txt'), 'r') as ff:
                    selected_d = [line.strip() for line in ff]
                    assert len(selected_d) == config["query_budget"]*round + config["initial_query_budget"]
                if os.path.exists(parent_path_r):
                    with open(os.path.join(parent_path_r, 'label.txt'), 'r') as ff:
                        selected_r = [line.strip() for line in ff]
                        assert len(selected_r) == config["query_budget"]*round + config["initial_query_budget"]

                    df_tr = current_prot[current_prot[person_id_col].astype(str).isin(selected_d)]
                    if with_ehr:
                        df_tr = df_tr.merge(ehr_train.drop(task_col, axis=1), on=person_id_col, how="left")
                    assert len(selected_d) == len(df_tr)
                    if len(df_tr)>0:
                        # shap_vals = []
                        X_tr = df_tr.drop([task_col, person_id_col], axis=1)
                        Y_tr = df_tr[task_col].astype(int).values
                        # for state in range(0,1):
    
                        auroc, auprc, mdl, y_prob_1_d = train_xgboost_model(X_tr, Y_tr,X_test, Y_test, state)
                        explainer = shap.TreeExplainer(mdl)
                        shap_vals=explainer.shap_values(X_test)
                        df_results.loc[len(df_results),:] = [latest_version, task_col, "SELECTA",
                                                                 len(selected_d), auroc, auprc, prevalence,
                                                                   fold_col, state]

                        
                        shap_var_1 = np.std(np.array(shap_vals), axis=0)
                        shap_mean_1 = np.mean(np.array(shap_vals), axis=0)
                        shap_median_1 = np.median(np.array(shap_vals), axis=0)
                        if with_ehr:
                            s_m1 = shap_mean_1[:-768]
                            s_med1 = shap_median_1[:-768]
                            s_v1 = shap_var_1[:-768]
                        else:
                            s_m1 = shap_mean_1
                            s_med1 = shap_median_1
                            s_v1 = shap_var_1
                        df_mean.loc[len(df_mean),:] = [task_col, fold, "SELECTA"] +  s_m1.tolist()
                        df_median.loc[len(df_median),:] = [task_col, fold, "SELECTA"] +  s_med1.tolist()

                        df_std.loc[len(df_std),:] = [task_col, fold, "SELECTA"] +  s_v1.tolist()
                        
                        dico_std["SELECTA-%s"%str(fold)] = shap_var_1
                        dico_mean["SELECTA-%s"%str(fold)] = shap_mean_1
                        dico_median["SELECTA-%s"%str(fold)] = shap_median_1
                        dico_X["SELECTA-%s"%str(fold)] = X_tr.columns
                    df_tr = current_prot[current_prot[person_id_col].astype(str).isin(selected_r)]
                    assert len(selected_d) == len(df_tr)
                    if with_ehr:
                        df_tr = df_tr.merge(ehr_train.drop(task_col, axis=1), on=person_id_col, how="left")
                    if len(df_tr)>0:
                 
                        X_tr = df_tr.drop([task_col, person_id_col], axis=1)
                        Y_tr = df_tr[task_col].astype(int).values
                        # for state in range(0,1):
                            
                        auroc, auprc, mdl, y_prob_1_r = train_xgboost_model(X_tr, Y_tr,X_test, Y_test, state)
                        explainer = shap.TreeExplainer(mdl)
                        shap_vals = explainer.shap_values(X_test)
                        df_results.loc[len(df_results),:] = [latest_version, task_col, "Random",
                                                         len(selected_r), auroc, auprc, prevalence,
                                                               fold_col, state]
                        shap_var_2 = np.std(np.array(shap_vals), axis=0)
                        shap_mean_2 = np.mean(np.array(shap_vals), axis=0)
                        shap_median_2 = np.median(np.array(shap_vals), axis=0)

                        if with_ehr:
                            s_m2 = shap_mean_2[:-768]
                            s_med2 = shap_median_2[:-768]
                            s_v2 = shap_var_2[:-768]
                        else:
                            s_m2 = shap_mean_2
                            s_med2 = shap_median_2
                            s_v2 = shap_var_2
                        
                        dico_std["Random-%s"%str(fold)] = shap_var_2
                        dico_mean["Random-%s"%str(fold)] = shap_mean_2
                        dico_median["Random-%s"%str(fold)] = shap_median_2
                        
                        dico_X["Random-%s"%str(fold)] = X_tr.columns
                        
                        df_mean.loc[len(df_mean),:] = [task_col, fold, "Random"] +  s_m2.tolist()
                        df_median.loc[len(df_mean),:] = [task_col, fold, "Random"] +  s_med2.tolist()
                        df_std.loc[len(df_std),:] = [task_col, fold, "Random"] +  s_v2.tolist()
                        
                        
                        chosen_d =ehr_test[["person_id"]].merge(task, on="person_id")
                        chosen_d["risk SELECTA"] = y_prob_1_d.tolist()
                        chosen_d["risk Random"] = y_prob_1_r.tolist()
                        chosen_d["fold"] =fold                      
                        chosen_d["version"] =latest_version
    
                        df_all_test.append(chosen_d)
    dd = pd.concat(df_all_test)
    return dico_std, dico_mean, dico_X, df_results, dd, df_mean, df_std, df_median