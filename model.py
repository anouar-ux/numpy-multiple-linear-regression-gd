"""
NumPy Multiple Linear Regression GD

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - shuffle_xy
def shuffle_xy(X, y, seed=42):
    """Randomly permute feature rows and targets together.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Feature matrix.
    y : np.ndarray, shape (n,)
        Target vector.
    seed : int, optional
        RNG seed for reproducibility (default 42).

    Returns
    -------
    X_shuffled : np.ndarray, shape (n, d)
    y_shuffled : np.ndarray, shape (n,)
    """
    # TODO: Return (X, y) under one shared seeded row permutation

    n=X.shape[0]
    np.random.seed(seed)
    idx=np.random.permutation(n)
    return (X[idx,:],y[idx])

# Step 2 - split_train_val_test
def split_train_val_test(X, y, train_frac=0.6, val_frac=0.2):
    # TODO: Slice already-shuffled data into contiguous train/val/test partitions...
    n=X.shape[0]
    n_train=int(n*train_frac)
    n_val=int(n*val_frac)
    n_test=n-(n_val+n_train)

    X_train,y_train= X[:n_train,:],y[:n_train]
    X_val,y_val=X[n_train:n_train+n_val,:],y[n_train:n_train+n_val]
    X_test,y_test=X[n-n_test:,:],y[n-n_test:]

    return (X_train, y_train, X_val, y_val, X_test, y_test)

# Step 3 - compute_feature_stats
def compute_feature_stats(X):
    # TODO: Compute per-feature mean and std; replace std of 0 with 1
    mu =np.mean(X, axis=0)
    std=np.std(X,axis=0)
    std=np.where(std==0,1.0,std)

    return (mu,std)

# Step 4 - standardize_features
def standardize_features(X, mean, std):
    # TODO: Apply z-score normalization using precomputed training mean and std.
    return (X-mean)/std

# Step 5 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to feature matrix X
    n=X.shape[0]
    col=np.ones((n,1))
    return np.hstack([col,X])

# Step 6 - prepare_design_matrix
def prepare_design_matrix(X, mean, std):
    # TODO: Standardize features then add the bias column to form the design matrix.
    return add_bias_column(standardize_features(X,mean,std))

# Step 7 - predict_linear
def predict_linear(X, weights):
    """Compute linear predictions y_hat = X @ weights.

    Args:
        X: Design matrix of shape (n, d_in), often including a bias column.
        weights: Weight vector of shape (d_in,).

    Returns:
        Predicted targets of shape (n,).
    """
    # TODO: Return the predicted target vector from X and weights
    return X@weights

# Step 8 - mse_loss
def mse_loss(y_true, y_pred):
    # TODO: Return the average of squared residuals as a scalar float.
    return np.mean((y_pred-y_true)**2)

# Step 9 - mse_gradient
def mse_gradient(X, y_true, y_pred):
    # TODO: Return the analytic MSE gradient w.r.t. weights: (2/n) X^T (y_pred - y_true)
    n=X.shape[0]
    grad=2* X.T @ (y_pred-y_true)/n

    return grad

# Step 10 - normal_equation
def normal_equation(X, y):
    # TODO: Solve for the closed-form least-squares weights via the normal equation.
    A,b=X.T @X, X.T@y

    return np.linalg.solve(A,b)

# Step 11 - initialize_weights
def initialize_weights(n_features, seed=None):
    # TODO: Return (n_features,) weights sampled from N(0, 0.01)
    if seed != None:
        np.random.seed(seed)
    
    return np.random.normal(0,0.01,n_features)

# Step 12 - gd_step
def gd_step(X, y, weights, lr):
    """Run one full-batch gradient descent update on the weights.

    Args:
        X: Design matrix of shape (n, d_in).
        y: Target vector of shape (n,).
        weights: Current weight vector of shape (d_in,).
        lr: Learning rate (float).

    Returns:
        Updated weight vector of shape (d_in,).
    """
    # TODO: return the updated weight vector after one MSE gradient step
    y_pred=predict_linear(X,weights)
    grad=mse_gradient(X,y,y_pred)
    weights-= lr*grad
    return weights

# Step 13 - epoch_train_val_losses
def epoch_train_val_losses(X_train, y_train, X_val, y_val, weights):
    """Evaluate MSE on train and validation sets for the current weights.

    Args:
        X_train: Training design matrix of shape (n_tr, d_in).
        y_train: Training targets of shape (n_tr,).
        X_val: Validation design matrix of shape (n_va, d_in).
        y_val: Validation targets of shape (n_va,).
        weights: Weight vector of shape (d_in,).

    Returns:
        (train_loss, val_loss) as plain floats.
    """
    # TODO: return the pair (train_loss, val_loss) as MSE floats
    y_t_pred,y_v_pred=X_train@weights,X_val@weights
    return(mse_loss(y_train,y_t_pred),mse_loss(y_val,y_v_pred))

# Step 14 - update_early_stop_state
def update_early_stop_state(val_loss, best_val_loss, wait, weights, best_weights, patience):
    # TODO: Update best weights and patience counter; signal stop when val loss stalls...
    if val_loss<best_val_loss:
        wait=0
        best_val_loss=val_loss
        best=weights.copy()
        return (best_val_loss,wait,best,False)
    
    else:
        wait+=1
        stop=wait>=patience

    return (best_val_loss,wait,best_weights,stop)

# Step 15 - init_training_state
def init_training_state(n_features, seed=None):
    # TODO: Build the initial training-state dictionary for the GD epoch loop.
    D={}
    D['weights']=initialize_weights(n_features,seed)
    D['best_weights']=D['weights'].copy()
    D['best_val_loss']=np.inf
    D['wait']=0
    D['stopped']=False
    D['train_losses']=[]
    D['val_losses']=[]

    return D

# Step 16 - run_one_epoch
def run_one_epoch(state, X_train, y_train, X_val, y_val, lr, patience):
    """Perform one GD step, log losses, and refresh early-stopping on state.

    Args:
        state: Dict with keys weights, best_weights, best_val_loss, wait,
            stopped, train_losses, val_losses.
        X_train: Training design matrix of shape (n_tr, d_in).
        y_train: Training targets of shape (n_tr,).
        X_val: Validation design matrix of shape (n_va, d_in).
        y_val: Validation targets of shape (n_va,).
        lr: Learning rate (float).
        patience: Early-stopping patience (int).

    Returns:
        Updated state dict.
    """
    # TODO: Take one GD step, log train/val losses, refresh early-stopping fields...

    new_weights=gd_step(X_train,y_train,state['weights'],lr)
    train_l,val_l=epoch_train_val_losses(X_train,y_train,X_val,y_val,new_weights)
    best_val_loss,wait,best_weights,stop=update_early_stop_state(val_l, state['best_val_loss'], state['wait'], new_weights, state['best_weights'], patience)


    state['train_losses'].append(train_l)
    state['val_losses'].append(val_l)
    
    
    
    state['best_val_loss']=best_val_loss
    state['wait']=wait
    state['stopped']=stop
    state['best_weights']=best_weights
    state['weights']=new_weights

    return state

# Step 17 - train_batch_gd
def train_batch_gd(X_train, y_train, X_val, y_val, lr, epochs, patience, seed=None):
    # TODO: Train weights with full-batch GD for up to epochs, with early stopping.
    n_features=X_train.shape[1]
    state=init_training_state(n_features, seed)

    for _ in range(epochs):

        state=run_one_epoch(state, X_train, y_train, X_val, y_val, lr, patience)
        
        if state['stopped']:
            break
        
    return (state['best_weights'], state['train_losses'], state['val_losses'])

# Step 18 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: Compute the mean absolute error between true targets and predictions

    AE= np.abs(y_true-y_pred)
    
    return np.mean(AE)

# Step 19 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    # TODO: Return the root mean squared error between y_true and y_pred.
    SE=(y_true-y_pred)**2

    return np.sqrt(np.mean(SE))

# Step 20 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute the coefficient of determination R^2.
    SE,ME=np.mean((y_true-y_pred)**2),np.mean((y_true-np.mean(y_true))**2)

    if ME==0:
        return float("nan")

    return 1-SE/ME

# Step 21 - evaluate_regression
def evaluate_regression(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, and R^2 into one metrics dictionary for test-set reporting.
    D={}
    D['mae']=mean_absolute_error(y_true, y_pred)
    D['rmse']=root_mean_squared_error(y_true, y_pred)
    D['r2']=r_squared(y_true, y_pred)

    return D

# Step 22 - learning_curve_data
def learning_curve_data(train_losses, val_losses):
    # TODO: Return epoch indices and loss series for external plotting...
    n = len(train_losses)

    train_list=[float(x) for x in train_losses]
    val_list=[float(x) for x in val_losses]

    return(list(range(1, n + 1)),train_list, val_list)

# Step 23 - weights_l2_distance
def weights_l2_distance(w_gd, w_closed):
    # TODO: Compute the L2 distance between two weight vectors
    diff= (w_gd-w_closed)**2

    return np.sqrt(np.sum(diff))

# Step 24 - create_lr_model
def create_lr_model(learning_rate=0.01, epochs=1000, patience=50,
                    seed=0):
    # Hyperparamètres copiés tels quels ; champs "fit" à None ; deux listes
    # vides DISTINCTES (littéraux séparés) pour éviter l'aliasing.
    return {
        'learning_rate': learning_rate,
        'epochs': epochs,
        'patience': patience,
        'seed': seed,
        'weights': None,
        'normal_weights': None,
        'mean': None,
        'std': None,
        'train_losses': [],
        'val_losses': [],
    }

# Step 25 - fit_lr_model
def fit_lr_model(model, X_train, y_train, X_val, y_val):
    # 1) Stats de standardisation sur le TRAIN uniquement (pas de fuite de la val)
    mu, std = compute_feature_stats(X_train)

    # 2) Matrices de design (n, d+1) : z-score puis colonne de biais
    X_train_design = prepare_design_matrix(X_train, mu, std)
    X_val_design = prepare_design_matrix(X_val, mu, std)

    # 3) Descente de gradient batch avec les hyperparamètres stockés
    lr, epochs = model['learning_rate'], model['epochs']
    patience, seed = model['patience'], model['seed']
    weights, train_losses, val_losses = train_batch_gd(
        X_train_design, y_train, X_val_design, y_val,
        lr, epochs, patience, seed=seed)

    # 4) Solution fermée. Si X^T X est singulière (features colinéaires ou
    # constantes), solve échoue : on prend alors la solution de norme minimale
    # via la pseudo-inverse, qui minimise aussi le MSE.
    try:
        normal_weights = normal_equation(X_train_design, y_train)
    except np.linalg.LinAlgError:
        normal_weights = np.linalg.pinv(X_train_design) @ y_train

    # 5) Écriture dans le MÊME dict (hyperparamètres conservés)
    model['mean'] = mu
    model['std'] = std
    model['weights'] = weights
    model['normal_weights'] = normal_weights
    model['train_losses'] = train_losses
    model['val_losses'] = val_losses
    return model

# Step 26 - predict_lr_model
def predict_lr_model(model, X):
    # TODO: Return predicted targets for raw X using the fitted model.
    weights=model['weights']
    mean,std=model['mean'],model['std']

    newX=prepare_design_matrix(X, mean, std)

    ypred=predict_linear(newX, weights)

    return ypred

# Step 27 - score_lr_model
import numpy as np
def score_lr_model(model, X, y):
    # TODO: Predict on raw features and return MAE, RMSE, and R^2 metrics.
    ypred= predict_lr_model(model, X)

    return evaluate_regression(y, ypred)

# Step 28 - compare_with_normal_equation
def compare_with_normal_equation(model):
    # TODO: Return the L2 distance between GD and normal-equation weights.
    n_w,w=model['normal_weights'],model['weights']

    d= weights_l2_distance(n_w, w)

    return d

