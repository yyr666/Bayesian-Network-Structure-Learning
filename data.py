import numpy as np

class Data:
    """
    Class to handle data loading and preprocessing.
    Supports both Continuous ('C') and Discrete ('D') data types.
    """
    def __init__(self, data_type, known_arity=None):
        """
        Initialize the Data object.
        
        Args:
            data_type (str): Type of data, 'C' for continuous, 'D' for discrete.
            known_arity (None | int | list[int]): True arity information for
                discrete data. If int, all variables use the same arity.
                If list, length must equal number of variables.
        """
        self.n = 0  # Number of nodes
        self.ndata = 0  # Number of data points
        self.data = np.zeros((self.ndata, self.n))  # Data matrix
        self.data_type = data_type
        self.known_arity = known_arity
        self.arity = [] # Arity of each variable (for discrete data)

    def load_data(self, filename: str):
        """
        Load data from a text file.
        
        Args:
            filename (str): Path to the data file.
        """
        # The headerless input has one observation per row and one network variable per column.
        # Column indices here are the vertex indices used in parent sets and the output graph.
        self.data = np.loadtxt(filename, dtype=float)
        if self.data_type=='C':
            self.data -= np.mean(self.data, axis=0)  # Center the data
        self.ndata = self.data.shape[0]  # Number of data points
        self.n = self.data.shape[1]  # Number of nodes
        # Arity determines the discrete BIC parameter count, including any declared but unobserved states.
        if self.data_type=='D':
            if self.known_arity is None:
                # Fallback: infer from observed sample values.
                self.arity = []
                for col in range(self.data.shape[1]):
                    unique_values = np.unique(self.data[:, col])
                    self.arity.append(len(unique_values))
            elif isinstance(self.known_arity, int):
                # Use true fixed arity for all variables.
                self.arity = [self.known_arity] * self.n
            else:
                if len(self.known_arity) != self.n:
                    raise ValueError(
                        f"known_arity length {len(self.known_arity)} != n {self.n}"
                    )
                self.arity = [int(v) for v in self.known_arity]


    def print_data(self):
        print('Number of nodes:', self.n)
        print('Number of data points:', self.ndata)