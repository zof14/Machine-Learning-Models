
import numpy as np
from sklearn.preprocessing import OneHotEncoder


class MLP:
    def __init__(self,inputLayer,hiddenLayer, outputLayer, seed=0, epislom = 0.12):
        np.random.seed(seed)
        

        self.hiddenLayer = list(hiddenLayer)
        layers = [inputLayer] + self.hiddenLayer + [outputLayer]
        self.thetas = []
        for i in range(len(layers)-1):
            into = layers[i]
            outgoing = layers[i+1]
            theta = np.random.uniform(-epislom,epislom,(outgoing,into+1))
            self.thetas.append(theta)
   
  
    def _size(self,x):
        return x.shape[0]
    
   
    def _sigmoid(self,z):
        return 1.0 / (1.0 + np.exp(-z))

     
    def _sigmoidPrime(self,a):
        return a * (1.0 - a)

 
    def feedforward(self,x):
        
        m = self._size(x)
        len_th = len(self.thetas)

        a = [None] * (len_th + 1)
        z = [None] * len_th
        a[0] = np.hstack([np.ones((m, 1)), x])
        for i in range(len_th):
            z[i] = a[i] @ self.thetas[i].T
            a[i+1] = self._sigmoid(z[i])
            if i < len_th - 1:
                a[i+1] = np.hstack([np.ones((m, 1)), a[i+1]])

        return a, z
    
    def compute_cost(self, yPrime,y, lambda_): 
        J = 0
        m = y.shape[0]
        J = (-1/m) * np.sum(y * np.log(yPrime) + (1 - y) * np.log(1 - yPrime))
        J += self._regularization_cost(m, lambda_)
        return J
    

    def predict(self,x):
        a, b = self.feedforward(x)
        output = a[-1]   
        p = np.argmax(output, axis=1)
        return p.reshape(-1, 1)
    
    def compute_gradients(self, x, y, lambda_):
        
        m = self._size(x)
        len_th = len(self.thetas)
        a, z = self.feedforward(x)
        deltas = [None] * len_th
        deltas[-1] = a[-1] - y
        
        for i in range(len_th - 2, -1, -1):
            deltas[i] = (deltas[i+1] @ self.thetas[i+1][:, 1:]) * self._sigmoidPrime(a[i+1][:, 1:]) 
        grads = [np.zeros_like(theta) for theta in self.thetas]
        for n in range(len_th):
            grads[n] = (1/m) * (deltas[n].T @ a[n])
            grads[n][:, 1:] += (lambda_/m) * self.thetas[n][:, 1:]  
        J = self.compute_cost(a[-1], y, lambda_)
        return J, grads
 
    def _regularization_cost(self, m, lambda_):
        reg = 0
        for theta in self.thetas:
            reg += np.sum(theta[:, 1:]**2)
        return (lambda_ / (2*m)) * reg
    
    def backpropagation(self, x, y, alpha, lambda_, numIte, verbose=0):
        Jhistory = []
        len_th = len(self.thetas)
        for i in range(numIte):
         
            J, gradients = self.compute_gradients(x, y, lambda_)
            Jhistory.append(J)
            for j in range(len_th):
                self.thetas[j]-=alpha*gradients[j]
            if verbose > 0 :
                if i % verbose == 0 or i == (numIte-1):
                    print(f"Iteration {(i+1):6}: Cost {float(J):8.4f}   ")
        
        return Jhistory
    
def one_hot_encoding(Y):
    Y = np.reshape(Y, (-1, 1))
    encoder = OneHotEncoder(sparse_output=False)
    YEnc = encoder.fit_transform(Y)
    return YEnc

def accuracy(P,Y):
    P = np.asarray(P).flatten()
    Y = np.asarray(Y).flatten()
    correct = np.sum(P == Y)
    return correct / len(Y)
