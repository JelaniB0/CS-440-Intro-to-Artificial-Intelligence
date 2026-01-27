# naiveBayes.py
# -------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and Pieter 
# Abbeel in Spring 2013.
# For more info, see http://inst.eecs.berkeley.edu/~cs188/pacman/pacman.html

import util
import classificationMethod
import math

class NaiveBayesClassifier(classificationMethod.ClassificationMethod):
    """
    See the project description for the specifications of the Naive Bayes classifier.

    Note that the variable 'datum' in this code refers to a counter of features
    (not to a raw samples.Datum).
    """
    def __init__(self, legalLabels):
        self.legalLabels = legalLabels
        self.type = "naivebayes"
        self.k = 1 # this is the smoothing parameter, ** use it in your train method **
        self.automaticTuning = False # Look at this flag to decide whether to choose k automatically ** use this in your train method **

    def setSmoothing(self, k):
        """
        This is used by the main method to change the smoothing parameter before training.
        Do not modify this method.
        """
        self.k = k

    def train(self, trainingData, trainingLabels, validationData, validationLabels):
        """
        Outside shell to call your method. Do not modify this method.
        """

        # might be useful in your code later...
        # this is a list of all features in the training set.
        self.features = list(set([ f for datum in trainingData for f in datum.keys() ]))

        if (self.automaticTuning):
            kgrid = [0.001, 0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50]
        else:
            kgrid = [self.k]

        self.trainAndTune(trainingData, trainingLabels, validationData, validationLabels, kgrid)

    # finished class 12/4/2025 11:12 pm
    def trainAndTune(self, trainingData, trainingLabels, validationData, validationLabels, kgrid):
        """
        Trains the classifier by collecting counts over the training data, and
        stores the Laplace smoothed estimates so that they can be used to classify.
        Evaluate each value of k in kgrid to choose the smoothing parameter
        that gives the best accuracy on the held-out validationData.

        trainingData and validationData are lists of feature Counters.  The corresponding
        label lists contain the correct label for each datum.

        To get the list of all possible features or labels, use self.features and
        self.legalLabels.
        """

        "*** YOUR CODE HERE ***"
        # util.raiseNotDefined()
        
        bestK = None
        bestClassifier = None
        bestAccuracy = -1

        for k in kgrid:
            featureCounts = {label: util.Counter() for label in self.legalLabels}
            labelCounts = util.Counter()

            for i, data in enumerate(trainingData):
                label = trainingLabels[i]
                labelCounts[label] += 1
                for feature, count in data.items():
                    featureCounts[label][feature] += count  # This adds 0 or 1

            # Binary smoothing
            smoothedProbabilities = {label: {} for label in self.legalLabels}
            for label in self.legalLabels:
                for feature in self.features:
                    smoothedProbabilities[label][feature] = \
                        (featureCounts[label].get(feature, 0) + k) / (labelCounts[label] + 2 * k)

            correctPredictions = 0
            for i, data in enumerate(validationData):
                bestLabel = None
                bestLogProb = float('-inf')

                for label in self.legalLabels:
                    currProb = math.log(labelCounts[label]) - math.log(sum(labelCounts.values()))

                    for feature, count in data.items():
                        if feature in smoothedProbabilities[label]:
                            currProb += count * math.log(smoothedProbabilities[label][feature])
                

                    if currProb > bestLogProb:
                        bestLogProb = currProb
                        bestLabel = label

                if bestLabel == validationLabels[i]:
                    correctPredictions += 1

            accuracy = correctPredictions / len(validationData)
            # print(f"k={k}: accuracy={accuracy:.4f}")

            if accuracy > bestAccuracy:
                bestAccuracy = accuracy
                bestK = k
                bestClassifier = (featureCounts, labelCounts, smoothedProbabilities)
        
        self.bestK = bestK
        # print(f"Best K selected: {bestK}, Best Accuracy: {bestAccuracy}")
        self.featureCounts, self.labelCounts, self.smoothedProbabilities = bestClassifier
        return bestK, bestAccuracy


    def classify(self, testData):
        """
        Classify the data based on the posterior distribution over labels.

        You shouldn't modify this method.
        """
        guesses = []
        self.posteriors = [] # Log posteriors are stored for later data analysis (autograder).
        for datum in testData:
            posterior = self.calculateLogJointProbabilities(datum)
            guesses.append(posterior.argMax())
            self.posteriors.append(posterior)
        return guesses

    def calculateLogJointProbabilities(self, datum): # make sure to use binomial, NOT multinoimal. 
        """
        Returns the log-joint distribution over legal labels and the datum.
        Each log-probability should be stored in the log-joint counter, e.g.
        logJoint[3] = <Estimate of log( P(Label = 3, datum) )>

        To get the list of all possible features or labels, use self.features and
        self.legalLabels.
        """
        logJoint = util.Counter()

        "*** YOUR CODE HERE ***"
        # util.raiseNotDefined()
        totalSamples = sum(self.labelCounts.values())

        for label in self.legalLabels:
            logPrior = math.log(self.labelCounts[label]) - math.log(totalSamples)
            logJointProb = logPrior

            for feature in self.features:
                if feature in datum and datum[feature] > 0:
                    logJointProb += math.log(self.smoothedProbabilities[label][feature])
                else:
                    logJointProb += math.log(1 - self.smoothedProbabilities[label][feature])

            logJoint[label] = logJointProb

        return logJoint


    def findHighOddsFeatures(self, label1, label2):
        """
        Returns the 100 best features for the odds ratio:
                P(feature=1 | label1)/P(feature=1 | label2)

        Note: you may find 'self.features' a useful way to loop through all possible features
        """
        featuresOdds = []

        "*** YOUR CODE HERE ***"
        # util.raiseNotDefined() 
        for feature in self.features: # loop through all features
            prob1 = self.smoothedProbabilities[label1].get(feature, 1e-10)
            prob2 = self.smoothedProbabilities[label2].get(feature, 1e-10)

            oddsRatio = prob1 / prob2
            featuresOdds.append((feature, oddsRatio))

        featuresOdds.sort(key=lambda x: x[1], reverse=True) # sort by odds ratio in descending order, returns top 100 feats. 

        # print("here")
        # topFeatures = featuresOdds[:100]  # top 100 check
        # for y in range(28):
        #     row = ''
        #     for x in range(28):
        #         if (x, y) in [f[0] for f in topFeatures]:
        #             row += '#'
        #         else:
        #             row += ' '
        #     print(row)
            
        return featuresOdds[:100]
    

