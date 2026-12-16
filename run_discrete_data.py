import run_bayesian_network

# The final argument declares three states per variable, even if some states are absent from the sample.
run_bayesian_network.run('D',10, 5000, 0.5, 0, 3)