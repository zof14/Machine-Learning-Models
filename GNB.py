import numpy as np

class GaussianNaive:
    def fit(self,X,y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes = np.unique(y)
        num_classes = len(self.classes)
        num_features = X.shape[1]

        self.variances = np.zeros((num_classes,num_features))
        self.means = np.zeros((num_classes,num_features))
        self.pr = np.zeros(num_classes)

        for index, k in enumerate(self.classes):
            corr_X = X[y==k]
            self.means[index] = corr_X.mean(axis=0)
            self.variances[index] = corr_X.var(axis=0)
            self.pr[index] = corr_X.shape[0] / X.shape[0]
        return self
    
    def log_g(self,X):
        X = np.asarray(X)
        num = -0.5 * ((X[:,None,:] - self.means)**2) / self.variances 
        const = -0.5 * np.log(2 * np.pi * self.variances) 
        const = const[None,:,:]
        prob = num + const  
        return prob.sum(axis=2) 
        
    def predict(self,X):
        X = np.asarray(X)
        likelihood = self.log_g(X)
        prior = np.log(self.pr)
        return self.classes[np.argmax(likelihood + prior ,axis=1)]