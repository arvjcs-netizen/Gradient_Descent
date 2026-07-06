import copy, math
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=2)  

degree = 2
X_train = np.array([[0, 0], [1, 1], [2,2]])
y_train = np.array([1, 3, 9])
print(f"X Shape: {X_train.shape}, X Type:{type(X_train)})")
print(X_train)
print(f"y Shape: {y_train.shape}, y Type:{type(y_train)})")
print(y_train)
def createPolynomialFeatures(x, degree):
    poly_features = []
    for i in range(1, degree + 1):
        poly_features.append(np.power(x, i))
    return np.hstack(poly_features)
X_poly_train = createPolynomialFeatures(X_train, degree)

mu = np.mean(X_poly_train, axis = 0)
sigma = np.std(X_poly_train, axis = 0)

sigma[sigma == 0] = 1.0
X_scaled = (X_poly_train - mu)/sigma
w_init = np.zeros(X_scaled.shape[1])
b_init = 0
print("scaled")
print(X_scaled)

print(f"w_init shape: {w_init.shape}, b_init type: {type(b_init)}")
def predict(x, w, b):
    #x is the set of features 
    #w is the set of parameters
    #b is the constant parameter
    p = np.dot(x, w) + b
    return p
def compute_cost(x, y, w, b):
    #x is the matrix of x data points
    #y is the vector of y data points
    #w is the set of parameters
    #b is the constant parameter
    numXInput = x.shape[0]
    cost = 0.0 
    for i in range(numXInput):
        y_i = predict(x[i], w, b)
        cost += (y_i - y[i])**2
    cost = cost/(2*numXInput)
    return cost
def compute_gradient(x, y, w, b):
    #x is the matrix of x data points
    #y is the vector of y data points
    #w is the set of parameters
    #b is the constant parameter
    m,n = x.shape
    dw = np.zeros((n,))
    db = 0.0
    for i in range(m):
        err = predict(x[i], w, b) - y[i]
        for j in range(n):
            dw[j] = dw[j] + err*(x[i,j])
        db += err
    dw = dw/m
    db = db/m
    return db, dw
tmp_dj_db, tmp_dj_dw = compute_gradient(X_scaled, y_train, w_init, b_init)
print(f'dj_db at initial w,b: {tmp_dj_db}')
print(f'dj_dw at initial w,b: \n {tmp_dj_dw}')
def gradient_descent(x, y, w_in, b_in, compute_cost, compute_gradient, alpha, num_iters):
    cost_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        if i < 500000:
            cost_history.append(compute_cost(x,y, w, b))

        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i}: Cost {cost_history[-1]}")

        db, dw = compute_gradient(x, y, w, b)
        w = w - alpha * dw
        b = b - alpha * db

    return w, b, cost_history

w_scaled, b_scaled, hist = gradient_descent(X_scaled, y_train, w_init, b_init, compute_cost, compute_gradient, alpha= 0.1, num_iters=2000)
w_final = w_scaled/sigma
b_final = b_scaled - np.sum(w_final*mu)
print(w_final, b_final)