import abc
import logging
import math
import os
from time import perf_counter

import subprocess
import numpy as np
import pandas as pd

from . import optimizer, settings, datasets
from .optimizer import logistic_likelihood
from .datasets import Dataset
from .l2s_sampling import l2s_sampling
from IRT.eval_k_means_coresets_main.xrun import gen2
import pathlib
from scipy.sparse import diags
from scipy.stats import expon
from scipy.stats import norm

logger = logging.getLogger(settings.LOGGER_NAME)

_rng = np.random.default_rng()

#np.random.seed(27)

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

    def IRT(self, X, config=None ):
        #np.set_printoptions(precision=3)
        #NumberOfPeople=1000 # remove later this is just number of rows/columns of X
        #X= X[:,:NumberOfPeople]# remove later this is just number of rows/columns of X
     
        NumberOfPeople = X.shape[1]  # number of students
        
        NumberOfItems = X.shape[0]  # number of items
        
        
        
        logger.info(f"Running coreloop IRT with {NumberOfPeople} students and {NumberOfItems} items.")

        NumberOfIterations=5
        
        NumberOfGroups=11 #this is 'k' in our overleaf. 
    

        # Create a list of tuples
        mean = 100
        
        tuple_list = [[( (i-(NumberOfGroups//2))*3/NumberOfGroups + mean, -1) for i in range(NumberOfGroups)] for _ in range(NumberOfPeople)]
        #IF MAKING CHANGES IN TUPLE LIST, MAKE SAME CHANGES IN THETA
        # // is for integer division 
        
        # Convert the list of tuples to a NumPy array
        Beta = np.array(tuple_list)
        
        p_beta = []     
        for i in range (NumberOfGroups):
            print(Beta[0,i,0])
            p_beta.append(norm.pdf(Beta[0,i,0], mean, .5))
            
        print("pbeta is", p_beta)
        #quit()
        
        Alpha = np.vstack((np.ones(X.shape[0]) * 2.5, np.ones(X.shape[0]))).T
     
        #variables for coresets
        #Alpha_core = None  # Alpha
        #Beta_core = None  # Beta
        #y_core = None  # X
        #Gamma_core = None 
        

        All_Costs=np.zeros([NumberOfItems , NumberOfIterations +1])
        All_Costs[: , 0]=math.inf
        Past_Cost = math.inf
        Current_Cost = math.inf

        
        Gamma= np.empty((NumberOfPeople, NumberOfGroups))
       
        #print("_______________________________________________________________________")

        #print("Initial Alpha values are" ,  Alpha )
        
        #print("Initial Beta values are" , Beta)
        
        #print("Initial Gamma values are" , Gamma)

        #print("_______________________________________________________________________")

        # runtimes_df = pd.DataFrame(columns=['Alpha', 'Gamma'])

               
        Reshaped_Beta = np.reshape(Beta , (NumberOfPeople*NumberOfGroups , 2))
        
        if config is not None:
            sizes = config["sizes"]
            if sizes[1] == 0:
                print(Beta[:,0,:])
                quit()
                coreset, weights = self.get_reduced_matrix_and_weights(Beta[:,0,:], sizes[1])
                Beta_core = Reshaped_Beta[coreset]
                X_core = X[:, coreset]
        
                
        
        for i in range (NumberOfItems):
            y = X[i, :]
                        
            BestCost = math.inf
            BestAlpha = np.zeros(2)

            for iteration in range(NumberOfIterations):
                
                for j in range(NumberOfPeople):
                    sum=0

                    for k in range(NumberOfGroups):
        
                        p_beta_k = p_beta[k]  # we defined p_beta function above line 92
                    
                        z_ij = y[j]
                        alpha_i = Alpha[i]
                                            
                        #print(alpha_i)
                        #print(Beta[j,k ])
                        #print(np.dot(alpha_i, Beta[j,k ]))
                                            
                        exp_term = np.exp(-z_ij * np.dot(alpha_i, Beta[j,k ]))
        
                        #print(exp_term)
                        
                        Gamma[j,k] = (p_beta_k)* (1/(1+exp_term))
                 
                        sum+=Gamma[j,k]  

                    Gamma[j,:]=Gamma[j,:]/sum
                
                Reshaped_y = np.zeros([NumberOfPeople*NumberOfGroups,1])
                Reshaped_Gamma = np.reshape(Gamma, (NumberOfPeople*NumberOfGroups,1))
                
                Beta_core = Reshaped_Beta
                for j in range (len(Reshaped_y)):
                    Reshaped_y[j]=y[j%NumberOfPeople] #to repeat j values NumberOfPeople times for corresponding orders, RHS changes when j crosses a multiple of 5
                #print(Reshaped_y)
                y_core = (Reshaped_y)[:,0]
                Gamma_core = Reshaped_Gamma[:,0]
               
                if config is not None:
                    if sizes[1] != 0:
                        #print("Coreset size: ", sizes[1])
                        #print(np.shape(Reshaped_Gamma*Reshaped_Beta))
                        coreset, weights = self.get_reduced_matrix_and_weights(Reshaped_Gamma*Reshaped_Beta, sizes[1])
                        Beta_core = Reshaped_Beta[coreset]
                        y_core = (Reshaped_y[coreset])[:,0]
                        Gamma_core = (Reshaped_Gamma[coreset])[:,0]
                
                
                #print(y_core)
                #print(Beta_core)
                
                Z = datasets.make_Z(Beta_core,y_core)
                #print(Z)
                
                                                
                #Gamma_core = np.asarray(Gamma_core)
                #print(np.shape(weights*Gamma_core))
                #print(np.shape(Gamma_core))
                #quit()
                
                if config is not None:
                    if sizes[1] == 0:
                        #print("No coreset no cry2!")
                        #print(Alpha[i, :])
                        opt = optimizer.optimize_2PL(Z, w=Gamma_core, bnds=((0.01, 5), (-6, 6)), theta_init=Alpha[i, :])
                        #print(opt.fun)
                        #print(opt.x)
                    else:
                        #print(np.shape(Z))
                        opt = optimizer.optimize_2PL(Z, w=weights*Gamma_core, bnds=((0.01, 5), (-6, 6)), theta_init=Alpha[i, :])
                    
                Alpha[i,:] = opt.x
                
                if config is not None:
                    if sizes[1] == 0:
                        Current_Cost = logistic_likelihood(Alpha[i,:], Z)
                    else:
                        Current_Cost = logistic_likelihood(Alpha[i,:], Z, weights)
                
                if (Current_Cost < BestCost):
                    BestCost = Current_Cost
                    BestAlpha = opt.x
                    #All_Alphas[iteration+1]=Alpha
                      
                #All_Costs[ i , iteration+1 ] = Current_Cost
                All_Costs[ i , iteration+1 ] = Past_Cost-Current_Cost

                #if iteration >= 1:
                #    improvement = (Past_Cost - Current_Cost) / Past_Cost
                    #logger.info(f"Iteration {iteration + 1} has improved by {improvement}")
                 #   if np.absolute(improvement) < 0.001:
                        #logger.info(
                        #f"ended early because improvement of {Past_Cost - Current_Cost} is only a {improvement} fraction.")
                  #      break
                  
                Past_Cost = Current_Cost   
            
            
            print("Optimizing Alpha - " , i)
            print("Costs: " , All_Costs[i,:])
            Alpha[i,:] = BestAlpha          
            
        print ("_______________________________________________________________________________")       
        print ("Last iteration:")       
        print(All_Costs[:,NumberOfIterations])
        
       #final beta calculation chunk below
        Final_Beta = np.zeros([NumberOfPeople,2])
        for j in range(NumberOfPeople):
                    
            y = X[:, j]
            Z = datasets.make_Z(Alpha[:, 0:2], y)  # without third column of c's

       
            opt=optimizer.optimize_2PL(Z, w=None, bnds=((-300,300), (-1.0, -1.0)), theta_init=Final_Beta[j, :])  
            #print(opt.fun)
            #print(opt.x)
            Final_Beta[j,:]=opt.x #1 for each person is updated
        
        print("________________________________________________________________________________")
        
        print ("All_Costs are")
        print(All_Costs)
        print(np.asarray(All_Costs).shape)

        print(" Updated Alphas are")
        print(Alpha)
        
        print(" Updated Betas are")
        print(Final_Beta) 

        print("Updated Gammas are")
        print(Gamma)
        print("________________________________________________________________________________")  

        
   
        
    def run(self, threePL=False):
        X = self.dataset.get_X()
        
        #self.IRT(X)
        #self.IRT(X, theta_values=[1,2,3,4])

        logger.info("Running experiments...")

        def job_function(cur_config):
            logger.info(f"Current experimental config: {cur_config}")
            self.IRT(X,config=cur_config)

        for cur_config in self.get_config_grid():
           job_function(cur_config)

        logger.info("Done.")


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
