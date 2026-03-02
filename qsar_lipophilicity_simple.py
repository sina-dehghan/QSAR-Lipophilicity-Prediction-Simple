import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs                              # We need this for the finger prent conversations
from rdkit.Chem import Descriptors, AllChem, MACCSkeys           # for generating the fingerprint
from rdkit.Chem import rdMolDescriptors                          # V2: For generating fingerprint
from rdkit.Chem.Scaffolds import MurckoScaffold                  # V2: Added for Atom Pair fingerprint
                             
import joblib                                                    # for saving best model (Chat-GPT)
import pickle                                                    # For saving test data
import os                                                        # V2: for directory creation

                                                                 # check: test shap
from sklearn.model_selection import train_test_split             # for spliting them in the two group of training and testing
from sklearn.model_selection import KFold, cross_val_score       # V2: Optuna handles the search now
from sklearn.ensemble import RandomForestRegressor               # Importing the ML algorithem based on the ensemble of decision trees
from sklearn.ensemble import StackingRegressor                   # V2: added for combining multiple models
from sklearn.linear_model import Ridge                           # V2: added as base model for stacking
from sklearn.preprocessing import StandardScaler                 # V2: added to normalize features to same scale       
from sklearn.feature_selection import VarianceThreshold          # V2: added to remove useless features
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb                                            # It's used for the gradient boosting; builds many decisions trees, each correcting erros of the previous ones.

import time
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)        # Just becuase scikit-learn sometimes makes noisy warning


#   Phase 1: Loading data
# I am plaining to use the TDC dataset. (Therapeutics Data Commons)
def load_lipophilicity_data():
    print("=" * 75)
    print("STEP 1: Loading Lipophilicity Dataset")
    print("=" * 75)

    try:
        from tdc.single_pred import ADME            # The error is for the library; it's okay.
        #it's library that provides clean, ready-to-use datasets. So I don't have to clean datas too.
        # ADME: Absorption, Distribution, Metabolism, Excretion properties
        """example of tdc:
        from tdc.single_pred import ADME
        data = ADME(name = 'Caco2_Wang')
        df = data.get_data()
        splits = data.get_split()
        """
        print("Downloading dataset from Therapeutics Data Commons...")

        data = ADME(name='Lipophilicity_AstraZeneca')
        df = data.get_data()

        # In the V2 we want to remove the invalid SMILES upfront, previously only checked first 10
        # Previously these invalid SMILES were causing errors during descriptor generation, so we remove them now!

        valid_mask = df['Drug'].apply(lambda s: Chem.MolFromSmiles(s) is not None)
        n_invalid = (~valid_mask).sum()
        if n_invalid > 0:
            print(f" Remove {n_invalid} invalid SMILES")
        df = df[valid_mask].reset_index(drop=True)
        

        print(f"✓ Dataset loaded successfully!")
        print(f"  - Total molecules: {len(df)}")
        print(f"  - Columns: {list(df.columns)}")
        print(f"\nFirst few molecules: {df.head()}")
        print(f"\nLogD (pH 7.4) statistics:")                   # AstraZeneca dataset is measuring distribution coefficient (LogD),
                                                                # which accounts for ionization at pH 7.4. This is harder to predict
                                                                # than LogP becasue the model needs to implicitly learn pKa/ionizaiton behavior.
        print(df['Y'].describe())
        
        return df
    except ImportError:
        print("TDC not installed. Install with: pip install PyTDC")
        raise

# New: Validating dataset and checking the right columns that we need. (from Chat-GPT; must Check.)
def validate_dataset(df):
    
    print("\nValidating dataset...")
    
    # Check required columns
    required_cols = ['Drug', 'Y']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Check for empty dataset
    if len(df) == 0:
        raise ValueError("Dataset is empty!")
    
    # Check for minimum samples
    if len(df) < 100:
        print(f"WARNING: Only {len(df)} samples. Need at least 100 for reliable results.")
    
    # Check for missing values                          #check
    null_counts = df.isnull().sum()
    if null_counts.any():
        print(f"WARNING: Found missing values:\n{null_counts[null_counts > 0]}")
    
    # V2: now we have the invalide filtering in load_data section
    #    
    print("✓ Dataset validation complete")
    return True


# Phase 2: Molecular Descriptor Generation

def smiles_to_mol(smiles):
    # Converting SMILES string to RDKit molecule object.

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            pass                #print(f"Warning: Invalid SMILES string: {smiles}")
        return mol
    except Exception as e:
                                #print(f"Error processing SMILES '{smiles}': {str(e)}")
        return None


def generate_ecfp4_fingerprints(smiles_list):
    # Generate ECFP4 (Extended Connectivity Fingerprints) for molecules.
    print("\nGenerating ECFP4 Fingerprints...")
    fingerprints = []

    for smiles in smiles_list:
        mol = smiles_to_mol(smiles)
        if mol is not None:
            # Generate Morgan fingerprint (ECFP) with radius 2 (=ECFP4)
            # V2: reducing from 2048 to 1024 bits; since we're adding Mordred (1600+ features) and AtomPair (1024 bits)
            # (Less features = less overfitting risk)
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)   # radius is 2 since, 2x2=4 as we had for the ECFP4 and our fingerprint is 2048-bit vector (a long list of 0s and 1s)

            # Convert to numpy array
            arr = np.zeros((1024,))             # Size
            DataStructs.ConvertToNumpyArray(fp, arr)
            fingerprints.append(arr)
        else:
            # If molecule is invalid, use zeros
            fingerprints.append(np.zeros(1024))
        
    print(f"  ✓ Generated {len(fingerprints)} ECFP4 fingerprints (1024 bits each)")
    return np.array(fingerprints)


def generate_maccs_keys(smiles_list):
    # Generate MACCS (Molecular ACCess System) keys for molecules; a fixed set of 166 yes/no (0/1) questions about a molecule.
    # it's good for the quick similarity checking

    print("\nGenerating MACCS Keys...")
    maccs_list = []

    for smiles in smiles_list:
        mol = smiles_to_mol(smiles)
        if mol is not None:
            # Generate MACCS keys (167 bits, but first is always 0)
            # The point is that 0 is unused; so, 0 unused + 166 bits
            maccs = MACCSkeys.GenMACCSKeys(mol)
            arr = np.zeros((167,))
            DataStructs.ConvertToNumpyArray(maccs, arr)
            maccs_list.append(arr)
        else:
            maccs_list.append(np.zeros(167))
            # Using the invalid fp for the cases that the mol is None or SMILES is invalid.

    print(f"  ✓ Generated {len(maccs_list)} MACCS fingerprints (167 bits each)")
    return np.array(maccs_list)

"""
# ================= Old Function ===================
def generate_rdkit_descriptors(smiles_list):
    # Generating the RDkit Descriptors to calculate the properties. 
    print("\nGenerating RDKit Descriptors...")

    # creating a subset of usful descriptors
    descriptor_names = [
        'MolWt', 'NumHDonors', 'NumHAcceptors',            # Removing MolLogP ,which is RDKit's prediction of LogP, to check the model.
        'TPSA', 'NumRotatableBonds', 'NumAromaticRings',
        'NumAliphaticRings', 'FractionCSP3',               # Let's remove "HeavyAtomCount" and "MolMR", which are duplicates of MolWt
        'NumHeteroatoms', 'RingCount', 'NumSaturatedRings' # adding 'NumSaturatedRings'
    ]
    descriptor_data = []

    for smiles in smiles_list:
        mol = smiles_to_mol(smiles)
        if mol is not None:
            desc_values = []                                             # Descriptor values for one molecule.
            for desc_name in descriptor_names:
                try:    #getting the descriptor function form RDkit
                    desc_func = getattr(Descriptors, desc_name)         # Instead of Looping them all one by one we'll use "getattr"
                    value = desc_func(mol)
                    desc_values.append(value)
                except:
                    desc_values.append(0)
            descriptor_data.append(desc_values)
        else:
            descriptor_data.append([0] * len(descriptor_names))
    
    print(f"  ✓ Generated {len(descriptor_names)} RDKit descriptors for {len(smiles_list)} molecules")
    print(f"  Descriptors used: {', '.join(descriptor_names)}")

    return np.array(descriptor_data)
# =============== Old function ===================
"""

# =============== V2 New function ================

def generate_atom_pair_fingerprints(smiles_list):
    # V2: new funciton - Atom Pair fingerprints.
    # Atom Pair fingerprints capture pairs of atoms and their topological distance (how many bonds apart they are).
    # This information is different frrom what ECFP4 captures (it was considering the local neighborhoods).
    # All of these together will give the model a more complete picture of molecular structure.

    print(" Generating Atom Pair Fingerprints...")
    ap_list = []

    for smiles in smiles_list:
        mol = smiles_to_mol(smiles)
        if mol is not None:
            fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=1024)
            arr = np.zeros(1024)
            DataStructs.ConvertToNumpyArray(fp, arr)
            ap_list.append(arr)
        else:
            ap_list.append(np.zeros(1024))

    print(f"    ✓ Generated {len(ap_list)} Atom Pair fingerprints (1024 bits each)")
    return np.array(ap_list)

def generate_mordred_descriptors(smiles_list):
    # V2: another new function - Mordred molecular descriptors.
    # Previously we had 11 RDkit descriptors (MolWt, TPSA, NumHDonors, etc.)
    # But Mordred is canlulating 1,613 descriptors: Topological indices (Wiener, Zagreb, Balaban J); Electronic properties (partial charges, electronegativity)
    #  Autocorrelation descriptors (spatial patterns); Constitutional descriptors (atom/bond counts by type)
    print("  Generating Mordred Descriptors (1600+ features)...")
    print("    This takes a few minutes...")

    from mordred import Calculator, descriptors
    calc = Calculator(descriptors, ignore_3D=True)

    mols = [Chem.MolFromSmiles(smi) for smi in smiles_list]
    df_mordred = calc.pandas(mols, nproc=1)             # nproc=1 tells Mordred to run in the main process instead of spawning workers.
    df_mordred = df_mordred.apply(pd.to_numeric, errors='coerce') 

    # Mordred somtimes returns error objects instead of numbers; therefore, we need to clean the output
    n_before = df_mordred.shape[1]
    df_mordred = df_mordred.dropna(axis=1, thresh=int(0.9 * len(df_mordred)))
    print(f"    Dropped {n_before - df_mordred.shape[1]} descriptors with >10% missing values")

    # Fill remaining NaN with the column median
    df_mordred = df_mordred.fillna(df_mordred.median())
    
    # Replace infinity values (some descriptors produce Inf for certain molecules)
    df_mordred = df_mordred.replace([np.inf, -np.inf], np.nan)
    df_mordred = df_mordred.fillna(df_mordred.median())
    
    print(f"    ✓ Generated {df_mordred.shape[1]} valid Mordred descriptors")
    return df_mordred

# new function combines EVERYTHING.
#      The old combined was ECFP4(2048) + MACCS(167) + RDKit(11) = 2,226 features.
#      The new combined is ECFP4(1024) + MACCS(167) + AtomPair(1024) + Mordred(~1200) = ~3,400 features.
#      More diverse information = better predictions.

# # =============== End V2 New function ================


def generate_combined_descriptors_v2(smiles_list):
    # Combining all the descriptors; (Mordred + ECFP4 + MACCS + AtomPair)

    print("\n" + "=" * 75)
    print("STEP 2: Generating Molecular Features (V2 - Enhanced)")
    print("=" * 75)
    
    mordred_df = generate_mordred_descriptors(smiles_list)
    ecfp4 = generate_ecfp4_fingerprints(smiles_list)
    maccs = generate_maccs_keys(smiles_list)
    atom_pairs = generate_atom_pair_fingerprints(smiles_list)
    
    combined = np.hstack([mordred_df.values, ecfp4, maccs, atom_pairs])
    
    # Build feature names list (needed for SHAP explanations later)
    feature_names = (list(mordred_df.columns) + 
                     [f'ECFP4_{i}' for i in range(1024)] +
                     [f'MACCS_{i}' for i in range(167)] +
                     [f'AtomPair_{i}' for i in range(1024)])
    
    print(f"\n  Total features: {combined.shape[1]}")
    print(f"    Mordred: {mordred_df.shape[1]} | ECFP4: 1024 | MACCS: 167 | AtomPair: 1024")
    
    return combined, feature_names, list(mordred_df.columns)


# ======================== V2 NEW FUNCTION ========================

def clean_features(X, feature_name, correlation_threshold=0.95):
    # we have ~3,400 features that is good but most of them are redundant
    """Step A - Variance filter:
      Removes features that are almost always the same value.
      Example: If MACCS bit 5 is 0 for 99.9% of molecules, it's useless.
    
    Step B - Correlation filter:  
      If two features are >95% correlated, we keep one and remove the other.
      Example: MolWt and HeavyAtomCount (0.98 correlated) → keep only one.
      This is what we discussed fixing manually before; now it's automatic.
    
    Step C - Standard scaling:
      Makes all features have mean=0 and std=1.
      Example: MolWt ranges 100-800, but TPSA ranges 0-200. Without scaling,
      the model thinks MolWt is "bigger" and pays more attention to it."""
    
    print("\n" + "=" * 75)
    print("STEP 3: Cleaning Features (Remove Redundant, Scale)")
    print("=" * 75)
    
    original_count = X.shape[1]

    # Step A: Remove zero/near-zero variance features
    print(f" Starting with {original_count} features")
    var_selector = VarianceThreshold(threshold=0.01)
    X_var = var_selector.fit_transform(X)
    kept_mask = var_selector.get_support()
    feature_name = [f for f, k in zip(feature_name, kept_mask) if k]
    print(f" After variance filter: {X_var.shape[1]} features")

    #Step B: Removing highly correlated features (>0.95 correlation)
    print(f" Removing features correlated >{correlation_threshold}...")
    df_temp = pd.DataFrame(X_var, columns=feature_name)
    corr_matrix = df_temp.corr().abs()
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > correlation_threshold)]
    df_temp = df_temp.drop(columns=to_drop)
    feature_name = list (df_temp.columns)
    X_clean = df_temp.values
    print(f" After correlation filter: {X_clean.shape[1]} features")


    #Step C: Scale features to mean=0, std=1
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    print(f" Features scaled to mean=0, std=1")

    print(f"\n Summary: {original_count} → {X_scaled.shape[1]} features"
          f"({original_count - X_scaled.shape[1]} removed)")
    
    return X_scaled, feature_name, var_selector, scaler, to_drop


def scaffold_split(smiles_list, y, test_size=0.2):
    # V2: adding a new function for data splitting. (scaffold-based)
    # Previously we were using random splitting (train_test_split with random_state=42).
    # and it was putting both similar molecules in both train and test and this would be the model cheating,
    # beacues it has seen something almost identical
    # but scaffold split will groups molecules by their core structure (Murcko scaffold)
    # like asprin and all the salicylates will go to the same group

    print("\n" + "=" * 75)
    print("STEP 4: Splitting Data (Scaffold Split)")
    print("=" * 75)

    # Now we need to get the Murckko scaffold for each molecules
    # Murcko scaffold = the core ring system + linkers (or side chains)
    scaffolds = {}
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=False
        )
        if scaffold not in scaffolds:
            scaffolds[scaffold] = []
        scaffolds[scaffold].append(idx)
    
    # now we can sort these scaffold by group size (largest to smallest)
    scaffold_sets = sorted(scaffolds.values(), key=len, reverse=True)

    # then we can assign each to go in which group of train/val/test
    n_total = len(smiles_list)
    n_test = int (n_total * test_size)
    n_val = int(n_total * 0.1)                  #10% will go for validation

    test_idx, val_idx, train_idx = [], [], []

    for group in scaffold_sets:
        if len(test_idx) < n_test:
            test_idx.extend(group)
        elif len(val_idx) < n_val:
            val_idx.extend(group)
        else:
            train_idx.extend(group)
    

    print(f"  Unique scaffolds: {len(scaffolds)}")
    print(f"  Train: {len(train_idx)} molecules ({len(train_idx)/n_total:.0%})")
    print(f"  Validation: {len(val_idx)} molecules ({len(val_idx)/n_total:.0%})")
    print(f"  Test: {len(test_idx)} molecules ({len(test_idx)/n_total:.0%})")

    return train_idx, val_idx, test_idx
# ======================== V2 End of NEW FUNCTION ========================

# Phase 3: Machine Learning Model

def train_random_forest(X_train, y_train, X_test, y_test):  # Training Random Forest regression model.
    print("\n" + "=" * 80)
    print("Training Random Forest Model")
    print("=" * 80)


    # V2: will increase the n_estimators, and will reduce max_features further
    # I want each tree sees fewer (30%) to prevent memorizaiton, and I will increase the number of trees
    # Creating the model with 100 trees
    model = RandomForestRegressor(
        n_estimators=500,       # Number of trees (V2: was 100 → 500 (more trees = more stable))
        max_depth=12,           # Maximum depth of each tree (V2: was 20 → 12 (shallower = less overfitting))
        min_samples_split=10,   # Minimum samples to split a node (Increased from 5)
        min_samples_leaf=4,     # ← NEW: Minimum samples in leaves
        max_features=0.3,       # ← NEW: Use sqrt of features per tree (V2: was 'sqrt' → 0.3 (each tree sees 30% of features))
        random_state=42,        # for reproducibility
        n_jobs=-1,              # Use all CPU cores, 1= single core
    )

    # Train the model
    print("(RandomForest)Training...")
    model.fit(X_train, y_train) 
    # Train = model LEARNS the patterns of the 80% of data
    # X_train will be the numerical features. (In this case it would be the 80% of dataset.)
    # y_train will be the result of the Descriptors. (In this case would be the lipophilicites of 80% of daataset.)
    
    # Test = If the model can predict values for the new molecules.
    # X_test will be the remaining 20% of the dataset.
    # y_test will be lipophilicity of those 20% data.
    # Make predictions
    y_train_pred = model.predict(X_train)      # It's for checking the overfitting and underfiting of the model(from training datas) that it was trained with it.
    y_test_pred = model.predict(X_test)

    # Calculate performance metrics
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)

    print(f"\n✓ Training Complete!")
    print(f"\nTraining Set Performance:")
    print(f"  - R² Score: {train_r2:.4f}")
    print(f"  - RMSE: {train_rmse:.4f}")
    print(f"  - MAE: {train_mae:.4f}")
    print(f"\nTest Set Performance:")
    print(f"  - R² Score: {test_r2:.4f}")
    print(f"  - RMSE: {test_rmse:.4f}")
    print(f"  - MAE: {test_mae:.4f}")

    return {
        'model': model,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'test_mae': test_mae
    }


# V2 CHANGE: Completely replaced train_xgboost. (GridSearchCV to Optuna)
def train_xgboost(X_train, y_train, X_test, y_test, X_val=None, y_val=None, n_trials=80):    # Train an XGBoost regreesion model.
    # Xgboost is a gradient boosting model.
    # Building tree, which correct the previous tree    # Random forest is independent (we want to fix the previous mistakes)
    
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    print("\n" + "=" * 80)
    print("Training XGBoost Model (V2 - Optuna Tuning)")
    print("=" * 80)
    print(f"  Running {n_trials} Optuna optimization trials...")
    print(f"  (This replaces the old GridSearchCV - faster and better results)")

    # Optuna ojective function
    # it will try different hyper parameter combinaiotns and measures 5-fold cross-validation RMSE

    def objective(trial):
        params = {
            # V2: Optuna searches these ranges intelligently
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'max_depth': trial.suggest_int('max_depth', 2, 7),
            'min_child_weight': trial.suggest_int('min_child_weight', 5, 50),
            'subsample': trial.suggest_float('subsample', 0.5, 0.9),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.2, 0.7),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.001, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.001, 100.0, log=True),
            'gamma': trial.suggest_float('gamma', 0, 5.0),
            'n_estimators': 1000,
            'random_state': 42,
        }

        model = xgb.XGBRegressor(**params)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            model, X_train, y_train,
            cv=cv, scoring='neg_root_mean_squared_error', n_jobs=1
        )
        return -scores.mean()   # Optuna minimizes, so negate RMSE
    
    # how to run Optuna
    study = optuna.create_study(
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    best_params['n_estimators'] = 1000
    best_params['random_state'] = 42
    
    print(f"\n✓ Best parameters found by Optuna:")
    for k, v in best_params.items():
        if isinstance(v, float):
            print(f"    {k}: {v:.4f}")
        else:
            print(f"    {k}: {v}")
    print(f"  Best CV RMSE: {study.best_value:.4f}")



    """
    Old version:
    # Create model
    model = xgb.XGBRegressor(
        n_estimators=[150, 200, 250],           # Number of boosting rounds
        max_depth=[4, 5, 6],                # Maximum depth of tree.    (Reduced from 6, which was deep and ovverfit)
        min_child_weight=3,         # New: Prevents tiny leaves that fit noise
        gamma=0.1,                  # New: Making model more conservative for spliting
        reg_alpha=0.1,              # New: L1 regularization. Penalize large feature weights
        reg_lambda=1.0,             # New: L2 regularization
        learning_rate=[0.05, 0.1, 0.15],          # Step size for each tree
        subsample=0.8,              # Fraction of samples for each tree
        colsample_bytree=0.8,       # Fractino of features for each tree
        random_state=42
    )

    # Train the model
    print("(XgBoost)Training...")
    model.fit(X_train, y_train)
    """

    # --- Train final model with best params ---
    print("\n(XgBoost) Training with best parameters...")
    
    model = xgb.XGBRegressor(
        **best_params,
        early_stopping_rounds=50,
        eval_metric='rmse'
    )

    # If we have a validation set, use it for early stopping
    if X_val is not None and y_val is not None:
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        # Fall back to splitting off a validation chunk
        X_tr, X_v, y_tr, y_v = train_test_split(X_train, y_train, test_size=0.15, random_state=42)
        model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=False)
    

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate performace metrics
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)

    print(f"\n✓ Training Complete!")
    print(f"\nTraining Set Performance:")
    print(f"  - R² Score: {train_r2:.4f}")
    print(f"  - RMSE: {train_rmse:.4f}")
    print(f"  - MAE: {train_mae:.4f}")
    print(f"\nTest Set Performance:")
    print(f"  - R² Score: {test_r2:.4f}")
    print(f"  - RMSE: {test_rmse:.4f}")
    print(f"  - MAE: {test_mae:.4f}")

    # Check for overfitting
    if train_r2 - test_r2 > 0.1:
        print(f"\n⚠️  WARNING: Possible overfitting detected!")
        print(f"    Train R² ({train_r2:.4f}) >> Test R² ({test_r2:.4f})")
    else:
        print(f"\n  ✓ Good generalization: Train-Test gap = {train_r2 - test_r2:.3f}")

    return {
        'model': model,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'best_params': best_params,
        'cv_score': study.best_value
    }

# ======================== V2 NEW FUNCTIONS ========================
def build_stacking_model(best_xgb_params):
    # V2: adding stacking ensemble; becuase different models have different kind of error and it's getting to complicated, and I am understanding shit
    # will combine XGBoost + Random Forest(check) + Ridge(check)
    print("\n" + "=" * 80)
    print("Building Stacking Ensemble (V2)")
    print("=" * 80)

    xgb_model = xgb.XGBRegressor(**best_xgb_params)

    rf_model = RandomForestRegressor(
        n_estimators=500, max_depth=12, min_samples_split=10,
        min_samples_leaf=4, max_features=0.3, random_state=42, n_jobs=-1
    )

    ridge_base = Ridge(alpha=10.0)

    stacking = StackingRegressor(
        estimators=[
            ('xgb', xgb_model),
            ('rf',rf_model),
            ('ridge', ridge_base),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5, n_jobs=-1
    )

    print("  Models in the stack:")
    print("    1. XGBoost (optimized by Optuna)")
    print("    2. Random Forest (500 trees)")
    print("    3. Ridge Regression (linear baseline)")
    print("    → Combined by Ridge meta-learner")
    
    return stacking


def compute_shap_values(model, X_test, feature_names, save_dir):
    # V2: SHAP (Shapley additive exPlanations)
    # This is important becasuse we want to understand that which structural changes affect LogD
    # And if the SHAP highlights nonsense features, we know that the model is wrong

    print("\n" + "=" * 80)
    print("Computing SHAP Explanations (V2 - NEW)")
    print("=" * 80)

    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    

    #Check - ChatGPT
    try:
        explainer = shap.TreeExplainer(model)
    except (ValueError, TypeError) as e:
        print(f"  Note: Fixing SHAP/XGBoost 2.x compatibility...")
        print(f"  (Error was: {e})")
        
        tmp_path = os.path.join(save_dir, '_temp_xgb.json')
        model.save_model(tmp_path)
        
        booster = xgb.Booster()
        booster.load_model(tmp_path)
        os.remove(tmp_path)
        
        explainer = shap.TreeExplainer(booster)
        print(f"  ✓ Fixed! Using Booster-based explainer.")
    #Check - ChatGPT

    # Compute for a subset (200 molecules - full dataset)
    n_explain = min(200, len(X_test))
    X_explain = X_test[:n_explain]
    shap_values = explainer.shap_values(X_explain)

    print(f"  Computed SHAP values for {n_explain} test molecules")

    # Save summary plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values, X_explain,
        feature_names=feature_names,
        max_display=20, show=False
    )
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved SHAP summary plot to {save_dir}/shap_summary.png")
    
    # Save explainer for the web app
    joblib.dump(explainer, os.path.join(save_dir, 'shap_explainer.joblib'))
    print(f"  ✓ Saved SHAP explainer for web app")
    
    return explainer, shap_values


def compute_conformal_prediction(model, X_cal, y_cal, X_test, y_test, save_dir):
    #V2: Conformal Prediction for uncertainty
    """steps: 
    1. predict on the calibration test that we know the true values
    2. measure how wrong we are (true-predicted)
    3. we take 90% of these errors
    4. for new molecueles: Prediction ± 90% = 90% intercal
    """

    print("\n" + "=" * 80)
    print("Computing Conformal Prediction (V2 - NEW)")
    print("=" * 80)

    from mapie.regression import MapieRegressor

    mapie = MapieRegressor(estimator=model, cv='prefit', method='plus')
    mapie.fit(X_cal, y_cal)

    # get predicions with 90% confidence
    y_pred, y_intervals = mapie.predict(X_test, alpha=[0.1])

    # how often is the true value inside the interval?
    in_interval = ((y_test >= y_intervals[:, 0, 0]) & 
                   (y_test <= y_intervals[:, 1, 0]))
    coverage = in_interval.mean()
    avg_width = np.mean(y_intervals[:, 1, 0] - y_intervals[:, 0, 0])
    
    print(f"  90% confidence interval coverage: {coverage:.1%} (should be close to 90%)")
    print(f"  Average interval width: ±{avg_width/2:.3f} log units")

    # Save info needed to recreate intervals in the web app
    cal_preds = model.predict(X_cal)
    cal_residuals = np.abs(y_cal - cal_preds)
    
    conformal_info = {
        'cal_residuals': cal_residuals,
        'coverage': coverage,
        'avg_width': avg_width,
        'quantile_90': np.quantile(cal_residuals, 0.9),
    }
    
    joblib.dump(conformal_info, os.path.join(save_dir, 'conformal_info.joblib'))
    print(f"  ✓ Saved conformal prediction data")
    
    return conformal_info
# ======================== V2 End of NEW FUNCTIONS ========================

# New Phase 5: Saving model and datas, so we can use them for the visualization file (Chat-GPT)
def save_model_and_data(model_results, descriptor_type, model_type, X_test, y_test, y_test_pred, save_dir='saved_models'):
    import os

    # Create directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
        print(f"✓ Created '{save_dir}' directory")
    
    # Clean model name for filename (remove spaces)
    clean_model_name = model_type.replace(' ', '_')
    base_name = f"{descriptor_type}_{clean_model_name}"

    # 1.Save the trained model
    model_path = os.path.join(save_dir, f"{base_name}_model.pkl")
    joblib.dump(model_results['model'], model_path)

    # 2. Save test data and predictions
    data_path = os.path.join(save_dir, f"{base_name}_test_data.npz")
    np.savez(data_path, 
             X_test=X_test,
             y_test=y_test,
             y_test_pred=y_test_pred)
    
    # 3. Save metadata
    metadata_path = os.path.join(save_dir, f"{base_name}_metadata.txt")
    with open(metadata_path, 'w') as f:
        f.write(f"Descriptor Type: {descriptor_type}\n")
        f.write(f"Model Type: {model_type}\n")
        f.write(f"Test R²: {model_results['test_r2']:.4f}\n")
        f.write(f"Test RMSE: {model_results['test_rmse']:.4f}\n")
        f.write(f"Test MAE: {model_results['test_mae']:.4f}\n")
    
    print(f"  ✓ Saved {base_name} artifacts to '{save_dir}/'")

"""

# Phase 4: Model Comparison
def compare_descriptors_and_models(df):
    # Compare different descriptor types and models.
    # We need to test each descriptor (ECFP4, MACCS, RDKit, Combined) + model (Random Forest, XGBoost)
    # We need to show which combination works best!
    print("\n" + "=" * 80)
    print("COMPARING ALL DESCRIPTOR TYPES AND MODELS")
    print("=" * 80)

    results = []

    # perpearing the data
    smiles_list = df['Drug'].tolist()
    y = df ['Y'].values             # Column Y is related to the lipophilicity

    # Dictionary of descriptor generators
    descriptor_types = {
        'ECFP4': generate_ecfp4_fingerprints,
        'MACCS': generate_maccs_keys,
        'RDKit': generate_rdkit_descriptors,
        'Combined': generate_combined_descriptors
    }

    # Test each descriptor type
    for desc_name, desc_func in descriptor_types.items():
        print(f"\n{'=' * 80}")
        print(f"Testing Descriptor Type: {desc_name}")
        print(f"{'=' * 80}")

        # Generate descriptors
        X = desc_func(smiles_list)
        
        # Split data: 80% training, 20% testing(test_size=0.2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print(f"\nDataset split:")
        print(f"  - Training samples: {len(X_train)}")
        print(f"  - Test samples: {len(X_test)}")

        # Train Random Forest
        rf_results = train_random_forest(X_train, y_train, X_test, y_test)

        # New: Get predictions and save everything
        y_test_pred_rf = rf_results['model'].predict(X_test)
        save_model_and_data(rf_results, desc_name, 'Random Forest', 
                           X_test, y_test, y_test_pred_rf)

        results.append({
            'Descriptor': desc_name,
            'Model': 'Random Forest',
            'Test R²': rf_results['test_r2'],
            'Test RMSE': rf_results['test_rmse'],
            'Test MAE': rf_results['test_mae']
        })

        # Train XGBoost
        xgb_results = train_xgboost(X_train, y_train, X_test, y_test)

        # NEW: Get predictions and save everything
        y_test_pred_xgb = xgb_results['model'].predict(X_test)
        save_model_and_data(xgb_results, desc_name, 'XGBoost', 
                           X_test, y_test, y_test_pred_xgb)

        results.append({
            'Descriptor': desc_name,
            'Model': 'XGBoost',
            'Test R²': xgb_results['test_r2'],
            'Test RMSE': xgb_results['test_rmse'],
            'Test MAE': xgb_results['test_mae']
        })

        # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    return results_df
"""
# ==============
# Final Phase: MAIN EXECUTION
# ==============

# V2 CHANGE: The main function is restructured to use the new pipeline:
# OLD: Loop over 4 descriptor types × 2 models = 8 combinations (5 hours)
# NEW: Generate best descriptors once → tune once → train once → add SHAP + conformal (30 min)
#
# WHY: We already know Combined + XGBoost is best (from v1.0 results).
#      No need to re-test all 8 combinations. Instead, we focus on 
#      making the best combination BETTER.


def main(): 
# Main function that runs the entire QSAR pipeline.
    start_time = time.time() 
    banner = r"""
   ___  ____    _    ____    __  __    _    ____ _____ _____ ____  
  / _ \/ ___|  / \  |  _ \  |  \/  |  / \  / ___|_   _| ____|  _ \ 
 | | | \___ \ / _ \ | |_) | | |\/| | / _ \ \___ \ | | |  _| | |_) |
 | |_| |___) / ___ \|  _ <  | |  | |/ ___ \ ___) || | | |___|  _ < 
  \__\_\____/_/   \_\_| \_\ |_|  |_/_/   \_\____/ |_| |_____|_| \_\
    
    >>> Developed by: Sina Dehghan
    >>> Version: 2.0 (2026)

    Changes from v1.0:
    + Mordred descriptors (1600+ instead of 11)
    + Atom Pair fingerprints (NEW fingerprint type)
    + Optuna tuning (replaces GridSearchCV - faster & better)
    + Scaffold split (more realistic evaluation)
    + Feature cleaning (removes redundant features)
    + SHAP explanations (model interpretability)
    + Conformal prediction (uncertainty estimates)
    + Stacking ensemble (combines multiple models)
    """
    
    print("\n" + "=" * 80)
    print(banner)                   # (if you like the banner search for "ASCII Art Generator")
    print("=" * 80)    




    print("\n" + "=" * 80)
    print("QSAR LIPOPHILICITY PREDICTION PIPELINE v2.0")
    print("=" * 80)
    print("\nThis program will:")
    print("1. Load lipophilicity dataset from TDC")
    print("2. Generate enhanced descriptors (Mordred + ECFP4 + MACCS + AtomPair)")  # V2 CHANGE
    print("3. Clean and scale features")                                              # V2 NEW
    print("4. Split data using scaffold split")                                       # V2 CHANGE
    print("5. Tune XGBoost with Optuna")                                              # V2 CHANGE
    print("6. Build stacking ensemble")                                               # V2 NEW
    print("7. Compute SHAP explanations")                                             # V2 NEW
    print("8. Compute conformal prediction intervals")                                # V2 NEW
    print("9. Save everything for the web app")                                       # V2 NEW
    print("\n")
    

    # Create output directory for web app assets
    save_dir = 'app_assets'
    os.makedirs(save_dir, exist_ok=True)
    
    # --- STEP 1: Load data (same as v1) ---
    df = load_lipophilicity_data()
    validate_dataset(df)
    
    smiles_list = df['Drug'].tolist()
    y = df['Y'].values
    
    # --- STEP 2: Generate enhanced features (V2 - replaces old descriptor loop) ---
    X_raw, feature_names_raw, mordred_columns = generate_combined_descriptors_v2(smiles_list)
    
    # --- STEP 3: Clean features (V2 - NEW) ---
    X_clean, feature_names, var_selector, scaler, corr_drop_cols = clean_features(
        X_raw, feature_names_raw, correlation_threshold=0.95
    )
    
    # --- STEP 4: Scaffold split (V2 - replaces random train_test_split) ---
    train_idx, val_idx, test_idx = scaffold_split(smiles_list, y)
    
    X_train, y_train = X_clean[train_idx], y[train_idx]
    X_val, y_val = X_clean[val_idx], y[val_idx]
    X_test, y_test = X_clean[test_idx], y[test_idx]
    
    # --- STEP 5: Tune and train XGBoost (V2 - Optuna instead of GridSearchCV) ---
    xgb_results = train_xgboost(
        X_train, y_train, X_test, y_test, 
        X_val=X_val, y_val=y_val, n_trials=80
    )
    xgb_model = xgb_results['model']
    best_params = xgb_results['best_params']
    
    # --- STEP 6: Train Random Forest for comparison ---
    rf_results = train_random_forest(X_train, y_train, X_test, y_test)
    
    # --- STEP 7: Build and train stacking ensemble (V2 - NEW) ---
    print("\n" + "=" * 80)
    print("Training Stacking Ensemble")
    print("=" * 80)
    stacking_model = build_stacking_model(best_params)
    # Stacking needs enough data - combine train+val
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])
    print("  Training stacking model (this takes a few minutes)...")
    stacking_model.fit(X_train_full, y_train_full)
    
    y_stack_pred = stacking_model.predict(X_test)
    stack_r2 = r2_score(y_test, y_stack_pred)
    stack_rmse = np.sqrt(mean_squared_error(y_test, y_stack_pred))
    stack_mae = mean_absolute_error(y_test, y_stack_pred)
    print(f"\n  Stacking Test R²: {stack_r2:.4f} | RMSE: {stack_rmse:.4f} | MAE: {stack_mae:.4f}")

     # --- CHECKPOINT: Save models before SHAP (in case it crashes) ---
    print("\n  Saving intermediate checkpoint...")
    joblib.dump(xgb_model, os.path.join(save_dir, 'xgb_model.joblib'))
    joblib.dump(stacking_model, os.path.join(save_dir, 'stacking_model.joblib'))
    pipeline_info = {
        'scaler': scaler,
        'var_selector': var_selector,
        'corr_drop_cols': corr_drop_cols,
        'feature_names': feature_names,
        'mordred_columns': mordred_columns,
        'results': {
            'test_r2': xgb_results['test_r2'],
            'test_rmse': xgb_results['test_rmse'],
            'test_mae': xgb_results['test_mae'],
        },
        'best_params': best_params,
    }
    joblib.dump(pipeline_info, os.path.join(save_dir, 'pipeline_info.joblib'))
    print("  ✓ Checkpoint saved (models safe even if SHAP crashes)")
    
    # --- STEP 8: SHAP explanations (V2 - NEW) ---
    explainer, shap_values = compute_shap_values(xgb_model, X_test, feature_names, save_dir)
    
    # --- STEP 9: Conformal prediction (V2 - NEW) ---
    conformal_info = compute_conformal_prediction(
        xgb_model, X_val, y_val, X_test, y_test, save_dir
    )
    
    # --- STEP 10: Compare all models and save ---
    print("\n" + "=" * 80)
    print("FINAL RESULTS - V2.0")
    print("=" * 80)
    
    results_df = pd.DataFrame([
        {'Model': 'Random Forest', 'Test R²': rf_results['test_r2'], 
         'Test RMSE': rf_results['test_rmse'], 'Test MAE': rf_results['test_mae']},
        {'Model': 'XGBoost (Optuna)', 'Test R²': xgb_results['test_r2'], 
         'Test RMSE': xgb_results['test_rmse'], 'Test MAE': xgb_results['test_mae']},
        {'Model': 'Stacking Ensemble', 'Test R²': stack_r2, 
         'Test RMSE': stack_rmse, 'Test MAE': stack_mae},
    ])
    
    print("\n", results_df.to_string(index=False))
    
    # Find best model
    best_idx = results_df['Test R²'].idxmax()
    best_result = results_df.iloc[best_idx]
    
    print(f"\n  Best Model: {best_result['Model']}")
    print(f"  Test R²: {best_result['Test R²']:.4f}")
    
    # --- Decide which model to deploy ---
    # Use XGBoost for the web app (supports SHAP explanations)
    # unless stacking is significantly better (>0.02 R² improvement)
    if stack_r2 > xgb_results['test_r2'] + 0.02:
        deploy_model = stacking_model
        print(f"\n  → Deploying: Stacking (significantly better)")
    else:
        deploy_model = xgb_model
        print(f"\n  → Deploying: XGBoost (comparable + supports SHAP)")
    
    # --- Save everything for the web app ---
    print("\n" + "=" * 80)
    print("SAVING ASSETS FOR WEB APP")
    print("=" * 80)
    
    joblib.dump(deploy_model, os.path.join(save_dir, 'xgb_model.joblib'))
    joblib.dump(stacking_model, os.path.join(save_dir, 'stacking_model.joblib'))
    
    pipeline_info = {
        'scaler': scaler,
        'var_selector': var_selector,
        'corr_drop_cols': corr_drop_cols,
        'feature_names': feature_names,
        'mordred_columns': mordred_columns,
        'results': {
            'test_r2': xgb_results['test_r2'],
            'test_rmse': xgb_results['test_rmse'],
            'test_mae': xgb_results['test_mae'],
        },
        'best_params': best_params,
    }
    joblib.dump(pipeline_info, os.path.join(save_dir, 'pipeline_info.joblib'))
    
    print(f"\n  Saved to {save_dir}/:")
    for f in sorted(os.listdir(save_dir)):
        size = os.path.getsize(os.path.join(save_dir, f))
        print(f"    {f} ({size/1024:.0f} KB)")
    
    # Also save results CSV (same as v1)
    results_df.to_csv('qsar_results_v2.csv', index=False)
    print(f"\n✓ Results saved to 'qsar_results_v2.csv'")
    
    # --- Comparison with v1.0 ---
    print("\n" + "=" * 80)
    print("COMPARISON: V1.0 vs V2.0")
    print("=" * 80)
    print(f"\n  V1.0 (Combined + XGBoost, random split):  R² = 0.6876")
    print(f"  V2.0 XGBoost    (scaffold split):          R² = {xgb_results['test_r2']:.4f}")
    print(f"  V2.0 Stacking   (scaffold split):          R² = {stack_r2:.4f}")
    print(f"\n  NOTE: Scaffold split is harder than random split!")
    print(f"  A scaffold-split R² of ~0.65 ≈ random-split R² of ~0.75")
    print(f"\n  New features: SHAP ✓ | Conformal Prediction ✓ | Mordred ✓")
    
    elapsed_time = time.time() - start_time
    print(f"\n⏱ Total runtime: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")

    print("\n" + "=" * 80)
    print("NEXT STEP: Run the Gradio web app!")
    print("  python app.py")
    print("=" * 80)
    
    return results_df, deploy_model


if __name__ == "__main__":
    results = main()