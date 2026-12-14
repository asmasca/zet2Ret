import routines.fasterscipydists as stats
import scipy.stats as stats_print

def prepare_priors(priors):
    priors_ns = []
    priors_print = []
    labels = []
    for i in range(len(priors)):
        labels.append(priors[i][0])
        val = priors[i][2]
        scale = priors[i][3]
        if priors[i][1] == "U":
            priors_ns.append(stats.uniform(val,scale))
            priors_print.append(stats_print.uniform(val,scale))
        if priors[i][1] == "N":
            priors_ns.append(stats.norm(val,scale))
            priors_print.append(stats_print.norm(val,scale))
    return priors_ns,priors_print,labels
