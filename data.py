import numpy as np

class Data:
    """
    Class to handle data loading and preprocessing.
    Supports both Continuous ('C') and Discrete ('D') data types.
    """
    def __init__(self, data_type):
        """
        Initialize the Data object.
        
        Args:
            data_type (str): Type of data, 'C' for continuous, 'D' for discrete.
        """
        self.n = 0  # Number of nodes
        self.ndata = 0  # Number of data points
        self.data = np.zeros((self.ndata, self.n))  # Data matrix
        self.data_type = data_type
        self.arity = [] # Arity of each variable (for discrete data)

    def load_data(self, filename: str):
        """
        Load data from a text file.
        
        Args:
            filename (str): Path to the data file.
        """
        self.data = np.loadtxt(filename, dtype=float)
        if self.data_type=='C':
            self.data -= np.mean(self.data, axis=0)  # Center the data
        self.ndata = self.data.shape[0]  # Number of data points
        self.n = self.data.shape[1]  # Number of nodes
        if self.data_type=='D':
            for col in range(self.data.shape[1]): # take each feature
                unique_values = np.unique(self.data[:, col]) # number of values that can take
                self.arity.append(len(unique_values))


    def print_data(self):
        print('Number of nodes:', self.n)
        print('Number of data points:', self.ndata)