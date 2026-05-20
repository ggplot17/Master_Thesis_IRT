import abc
import logging
import math
import os
from time import perf_counter

import subprocess
import numpy as np
import pandas as pd

import optimizer, settings, datasets
from datasets import Dataset
from l2s_sampling import l2s_sampling
from eval_k_means_coresets_main.xrun import gen2
import pathlib
from scipy.sparse import diags
from scipy.stats import expon

logger = logging.getLogger(settings.LOGGER_NAME)

_rng = np.random.default_rng()

np.random.seed(27)

class BaseExperiment(abc.ABC):
    def __init__(
            self,
            num_runs,
            sizes,
            dataset: Dataset,
            results_filename,
    ):
        self.num_runs = num_runs
        self.sizes = sizes
        self.dataset = dataset
        self.results_filename = results_filename
        self.optimizer = optimizer

    @abc.abstractmethod
    def get_reduced_matrix_and_weights(self, Z, size):
        pass

    def get_config_grid(self):
        """
        Returns a list of configurations that are used to run the experiments.
        """
        grid = []
        for run in range(1, self.num_runs + 1):
            grid.append({"run": run, "sizes": self.sizes})

        return grid

    def IRT(self, X,  ):
        print("old code is running")
        NumberOfPeople=100 #user inputs this
        X_100 = pd.read_csv(settings.DATA_DIR / "Labels.csv", delimiter=";", header=0, index_col=0).T.to_numpy() * 2 - 1
        X_Subset= X_100[:,:NumberOfPeople]

        X=X_Subset

        n = X.shape[1]  # number of students
        m = X.shape[0]  # number of items
        logger.info(f"Running IRT with {n} students and {m} items.")
        
        NumberOfIterations=100
        NumberOfItems=m 
        
        NumberOfGroups=5
        # Define values and number of repetitions
        
        #BEFORE RUNNING, ENTER VALUES AS INPUT BELOW (NUMBER OF ENTRIES IN 'VALUES'= NUMBER OF GROUPS)
        values = np.array([1, 2, 3, 4, 5]) #user inputs this
        n = NumberOfPeople/NumberOfGroups #need to multiply and not divide
        # Number of repetitions (number of columns in X)

        # Repeat values and create Beta
        theta = np.tile(values, int(n))  
        theta=np.reshape(theta,(NumberOfPeople , 1))
        temp= -np.ones((NumberOfPeople ,1))
        

        Beta = np.hstack((theta, temp))

        print(X.shape)
        #Beta = np.hstack((theta, -np.ones(X.shape[1])))
        Alpha = np.vstack((np.ones(X.shape[0]) * 2.75, np.zeros(X.shape[0]))).T
       

        All_Alphas = np.zeros([NumberOfIterations+1,NumberOfItems,2])
        All_Alphas[0]=Alpha    
        All_Costs=np.zeros([NumberOfIterations+1])
        All_Costs[0]=math.inf
        sumCostOld = math.inf
        sumCostBest = math.inf

        # Define the shape of prob_beta
        num_rows = 10000  # Number of rows
        num_cols = 1  # Number of columns
        
        # Initialize prob_beta with random values between 0 and 1 of k x 1 dimensions
        #p_beta = np.random.rand(NumberOfGroups, 1)
        p_beta = np.random.normal(0, 1, size=(NumberOfGroups, 1)) #mean=0,SD=1
        
        Gamma = np.random.uniform(0, 1, NumberOfPeople )
        #Gamma = np.ones((NumberOfPeople  , 1 ))
        print('Gamma is',  Gamma)
        runtimes_df = pd.DataFrame(columns=['Alpha', 'Gamma'])
       
        for iteration in range(NumberOfIterations):  # here the number of iterations is set
            print("current iteration is")
            print(iteration)
            sumCost = 0
            for i in range(NumberOfItems): #no. of items=m=20 thats why 20 #here we set the number of alterating cycles between alpha and gamma 
                    #we calculate alpha_1 by using the (Overleaf) formula 
                    #i.e. alpha_i^{t+1} = \sum_{k = 1}^{K}  \sum_{j = 1}^{n} \gamma_{jk} [ \log (1+\exp[-z_{ij}(\alpha_i^{T} \beta_{jk} )]) ]
                    #note: gamma is taken as the initialised value above, z_ij is fixed, beta is fixed, alpha is taken as the initialised value above
                    #to do this, we pass weights=gamma, theta_init=alpha to the optimizer for calculating the log likelihood and multiplying it with gamma there.

                    y = X[i, :]
                
                    Z = datasets.make_Z(Beta, y)  
                    #print("gammas are")
                    #print(Gamma)
                    #opt = optimizer.optimize_2PL(Z, w=None, bnds=((0, 5), (-6, 6)), theta_init=Alpha[i, :])
                    opt = optimizer.optimize_2PL(Z, w=Gamma, bnds=((0, 5), (-6, 6)), theta_init=Alpha[i, :])

                    #opt = optimizer.optimize_2PL(Z, w=Gamma, theta_init=Alpha[i, :])
                    Alpha[i,] = opt.x
                    sumCost += opt.fun
            All_Alphas[iteration+1]=Alpha        
            All_Costs[iteration+1]=sumCost

            for j in range(NumberOfPeople):
                for k in range(NumberOfGroups):
                    beta_k = Beta[k, :]
                    
                    p_beta_k = p_beta[k,]  # we defined p_beta function above line 92
                    
                    for i in range(NumberOfItems):
                        z_ij = y[j]
                        alpha_i = Alpha[i]
                        exp_term = np.exp(-z_ij * np.dot(alpha_i, beta_k))
                         
                Gamma[j] = p_beta_k * 1 / (1 + exp_term)
                print("Gamma[j] is")
                print(Gamma[j])
                    #Gamma[j][k] =  sum_term

                    #now we caluclate gamma_i by using the formula \gamma_{jk} \propto [p(\beta_k) \frac{1}{(1+\exp[-z_{ij} (\alpha_i^{T} \beta_{jk})])}
                    #note: prob(beta) is already calculated outside the loop and that value is taken, z_ij and beta remain fixxed as before,
                    #but most importantly the alpha we take now is the value we got from the above optimization, i.e. alpha_i.                 
            #print(Alpha)
        #Alpha_final = np.zeros_like(Alpha)
            
            if sumCost < sumCostBest:
                bestIteration = iteration
                bestAlpha = Alpha
                bestBeta = Beta
                sumCostBest = sumCost

            if iteration >= 1:
                improvement = (sumCostOld - sumCost) / sumCostOld
                logger.info(f"Iteration {iteration + 1} has improved by {improvement}")
                if np.absolute(improvement) < 0.001:
                    logger.info(
                        f"ended early because improvement of {sumCostOld - sumCost} is only a {improvement} fraction.")
                    break
            sumCostOld = sumCost        
        
        
        print ("All_Alphas are")
        print(All_Alphas)
        print(np.asarray(All_Alphas).shape)
        
        print ("All_Costs are")
        print(All_Costs)
        print(np.asarray(All_Costs).shape)

       #beta calculation chunk below
        for i in range(NumberOfPeople):
                    
                y = X[:, i]
                Z = datasets.make_Z(Alpha[:, 0:2], y)  # without third column of c's

                #opt = optimizer.optimize_2PL(Z, w=None, theta_init=Beta[i, :])
                opt = optimizer.optimize_2PL(Z, w=None, bnds=((-6, 6), (-1.0, -1.0)), theta_init=Beta[i, :])
                Beta[i,] = opt.x
        #print(Beta)       

        #to get minimum alpha value and index
        minimum = (Alpha[0][0]) + (Alpha[0][1])
        minimumindex=0
        
        for i in range(len(Alpha)):
            if (((Alpha[i][0])+(Alpha[i][1])) < minimum):
                minimumindex=i 
                minimum=((Alpha[i][0])+(Alpha[i][1]))
                minimum_alpha = Alpha[i] 
        #print("Alpha tuple corresponding to minimum value amongst all items is" ,minimum_alpha) 
       # print("Minimum Value is ",minimum)
        #print("Index of minimum value is",minimumindex)
   
        
    def run(self):
        X = self.dataset.get_X()
        logger.info("Gaurika")
        self.IRT(X, )
        #self.IRT(X, theta_values=[1,2,3,4])

        logger.info("Running experiments...")

        #def job_function(cur_config):
         #   logger.info(f"Current experimental config: {cur_config}")
          #  self.IRT(X)

        #for cur_config in self.get_config_grid():
         #   job_function(cur_config)

        #logger.info("Done.")


class L2SExperiment(BaseExperiment):
    def __init__(
            self,
            dataset: Dataset,
            results_filename,
            sizes,
            num_runs
    ):
        super().__init__(
            num_runs=num_runs,
            sizes=sizes,
            dataset=dataset,
            results_filename=results_filename
        )

    def get_reduced_matrix_and_weights(self, Z, size):
        reduced_matrix, weights = l2s_sampling(Z, size=size)
        # reduced_matrix is only a vector of indexes!
        return reduced_matrix, weights


class UniformSamplingExperiment(BaseExperiment):
    def __init__(
            self,
            dataset: Dataset,
            results_filename,
            sizes,
            num_runs
    ):
        super().__init__(
            num_runs=num_runs,
            sizes=sizes,
            dataset=dataset,
            results_filename=results_filename
        )

    def get_reduced_matrix_and_weights(self, Z, size):
        reduced_matrix = np.random.choice(Z.shape[0], size=size, replace=False)
        weights = np.ones(size)
        # reduced_matrix is only a vector of indexes!
        return reduced_matrix, weights


class SensitivitySamplingExperiment(BaseExperiment):
    def __init__(
            self,
            dataset: Dataset,
            results_filename,
            sizes,
            num_runs
    ):
        super().__init__(
            num_runs=num_runs,
            sizes=sizes,
            dataset=dataset,
            results_filename=results_filename
        )

    def get_reduced_matrix_and_weights(self, Z, size):

        # Save data input for subprocess
        print(f"Current working directory: {os.getcwd()}")

        algorithm_exe_path = "IRT/eval_k_means_coresets_main/gs/build/gs"
        random_seed = gen2.generate_random_seed()
        cmd = [
            algorithm_exe_path,
            f"{self.results_filename}",  # Dataset
            pathlib.Path(
                f"IRT/eval_k_means_coresets_main/data/input/{self.results_filename}_{str(random_seed)}.txt.gz"),
            # Input path
            str(10),  # Number of clusters
            str(size),  # Coreset size
            str(random_seed),  # Random Seed
            "IRT/eval_k_means_coresets_main/data/output/",  # Output dir
        ]

        np.savetxt(f"IRT/eval_k_means_coresets_main/data/input/{self.results_filename}_{str(random_seed)}.txt.gz", Z,
                   delimiter=",")

        # Remove temporary result files
        file = pathlib.Path(f"IRT/eval_k_means_coresets_main/data/output/results_{str(random_seed)}.txt.gz")
        if file.exists():
            file.unlink()
        file = pathlib.Path(f"IRT/eval_k_means_coresets_main/data/output/done_{str(random_seed)}.out")
        if file.exists():
            file.unlink()

        print(f"Launching experiment with command:\n '{cmd}'")
        result = subprocess.run(
            args=cmd,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.PIPE
        )
        if result.returncode != 0:
            print("Got an error from the C++ Process:")
            print(result.returncode, result.stderr)
            print(result.stdout)

        # Load result file
        selection = np.loadtxt(f"IRT/eval_k_means_coresets_main/data/output/results_{str(random_seed)}.txt.gz",
                               delimiter=" ")

        # Remove temporary result files
        file = pathlib.Path(f"IRT/eval_k_means_coresets_main/data/output/results_{str(random_seed)}.txt.gz")
        if file.exists():
            file.unlink()
        file = pathlib.Path(f"IRT/eval_k_means_coresets_main/data/output/done_{str(random_seed)}.out")
        if file.exists():
            file.unlink()

        # Fill up to size with random columns
        weights = np.zeros(size)
        temp = selection[:, 0]
        weights[0:temp.shape[0]] = temp
        reduced_matrix = np.random.choice(Z.shape[0], size=size, replace=False)
        reduced_matrix = np.setdiff1d(reduced_matrix, selection[:, 1])
        reduced_matrix = np.concatenate((selection[:, 1].astype(int), reduced_matrix))[0:size]

        return reduced_matrix, weights





def fast_QR(X, p=1):
    """
    Returns Q of a fast QR decomposition of X.
    From https://github.com/chr-peters/efficient-probit-regression/blob/main/efficient_probit_regression/sampling.py
    """
    n, d = X.shape

    if p <= 2:
        sketch_size = d ** 2
    else:
        sketch_size = np.maximum(d ** 2, int(np.power(n, 1 - 2 / p)))

    f = np.random.randint(sketch_size, size=n)
    g = np.random.randint(2, size=n) * 2 - 1
    if p != 2:
        lamb = expon.rvs(size=n)

    # init the sketch
    X_sketch = np.zeros((sketch_size, d))
    if p == 2:
        for i in range(n):
            X_sketch[f[i]] += g[i] * X[i]
    else:
        for i in range(n):
            X_sketch[f[i]] += g[i] / np.power(lamb[i], 1 / p) * X[i]  # exponential distributed random variable

    R = np.linalg.qr(X_sketch, mode="r")
    R_inv = np.linalg.inv(R)

    Q = np.dot(X, R_inv)
    return Q

class L1LewisSamplingExperiment(BaseExperiment):
    """
    https://github.com/chr-peters/efficient-probit-regression/blob/main/efficient_probit_regression/lewis_sampling.py
    """

    def __init__(
            self,
            dataset: Dataset,
            results_filename,
            sizes,
            num_runs
    ):
        super().__init__(
            num_runs=num_runs,
            sizes=sizes,
            dataset=dataset,
            results_filename=results_filename
        )

    def _calculate_lewis_weights_fast(self, X, T=10):
        n = X.shape[0]
        w = np.ones(n)

        for i in range(T):
            # assert min(w) > 0, str(min(w))
            Wp = diags(np.power(w, -0.5))

            Q = fast_QR(Wp.dot(X), p=2)
            s = np.power(np.linalg.norm(Q, axis=1, ord=2), 2)
            w_nxt = np.power(w * s, 0.5)
            w = w_nxt

        return np.array(w + 1.0 / n, dtype=float)

    def get_reduced_matrix_and_weights(self, Z, size):
        s = self._calculate_lewis_weights_fast(Z)

        # calculate probabilities
        p = s / np.sum(s)
        w = 1 / (p * size)
        sample_indices = np.random.choice(Z.shape[0], size=size, replace=False, p=p)

        return sample_indices, w[sample_indices]



class L1LeverageScoreExperiment(BaseExperiment):
    """
    https://github.com/chr-peters/efficient-probit-regression/blob/main/efficient_probit_regression/sampling.py
    """

    def __init__(
            self,
            dataset: Dataset,
            results_filename,
            sizes,
            num_runs,
            fast_approx
    ):
        super().__init__(
            num_runs=num_runs,
            sizes=sizes,
            dataset=dataset,
            results_filename=results_filename
        )
        self.fast_approx = fast_approx


    def compute_leverage_scores(self, X: np.ndarray, p=1, fast_approx=True):
        """
            Computes leverage scores.
        """
        if not len(X.shape) == 2:
            raise ValueError("X must be 2D!")

        if not fast_approx:
            Q, *_ = np.linalg.qr(X)
        else:
            Q = fast_QR(X, p=p)

        leverage_scores = np.power(np.linalg.norm(Q, axis=1, ord=p), p)

        return leverage_scores


    def get_reduced_matrix_and_weights(self, Z, size):
        leverage_scores = self.compute_leverage_scores(Z, p=1, fast_approx=self.fast_approx)
        leverage_scores = leverage_scores + 1 / Z.shape[0]

        # calculate probabilities
        p = leverage_scores / np.sum(leverage_scores)
        w = 1 / (p * size)
        sample_indices = np.random.choice(Z.shape[0], size=size, replace=False, p=p)

        return sample_indices, w[sample_indices]
