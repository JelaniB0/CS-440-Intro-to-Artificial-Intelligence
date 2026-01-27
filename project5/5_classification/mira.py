# mira.py
# -------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and Pieter 
# Abbeel in Spring 2013.
# For more info, see http://inst.eecs.berkeley.edu/~cs188/pacman/pacman.html

# Mira implementation
import util
PRINT = True

class MiraClassifier:
    """
    Mira classifier.

    Note that the variable 'datum' in this code refers to a counter of features
    (not to a raw samples.Datum).
    """
    def __init__( self, legalLabels, max_iterations):
        self.legalLabels = legalLabels
        self.type = "mira"
        self.automaticTuning = False
        self.C = 0.001
        self.legalLabels = legalLabels
        self.max_iterations = max_iterations
        self.initializeWeightsToZero()

    def initializeWeightsToZero(self):
        "Resets the weights of each label to zero vectors"
        self.weights = {}
        for label in self.legalLabels:
            self.weights[label] = util.Counter() # this is the data-structure you should use

    def train(self, trainingData, trainingLabels, validationData, validationLabels):
        "Outside shell to call your method. Do not modify this method."

        self.features = trainingData[0].keys() # this could be useful for your code later...

        if (self.automaticTuning):
            Cgrid = [0.002, 0.004, 0.008]
        else:
            Cgrid = [self.C]

        return self.trainAndTune(trainingData, trainingLabels, validationData, validationLabels, Cgrid)

    # both this and findHighOddsFeatures done 12/6/2025 4:45 pm
    def trainAndTune(self, trainingData, trainingLabels, validationData, validationLabels, Cgrid):
        """
        This method sets self.weights using MIRA.  Train the classifier for each value of C in Cgrid,
        then store the weights that give the best accuracy on the validationData.

        Use the provided self.weights[label] data structure so that
        the classify method works correctly. Also, recall that a
        datum is a counter from features to values for those features
        representing a vector of values.
        """
        "*** YOUR CODE HERE ***"
        # util.raiseNotDefined()

        bestCWeights = {}
        cAccuracies = {}

        for C in Cgrid:
            self.initializeWeightsToZero()

            for iteration in range(self.max_iterations):
                for i in range (len(trainingData)):
                    f = trainingData[i]
                    y = trainingLabels[i]

                    scores = util.Counter()
                    for label in self.legalLabels:
                        scores[label] = self.weights[label] * f
                    
                    yHat = scores.argMax()

                    if yHat != y:
                        num = ((self.weights[yHat] - self.weights[y]) * f) + 1.0
                        denom = 2.0 * (f * f)

                        if denom > 0: # avoids division by 0
                            tau = min(C, num / denom)
                        else:
                            tau = 0

                        for feature in f: # updated weights elaborated from class/given algorithm
                            self.weights[y][feature] += tau * f[feature]
                            self.weights[yHat][feature] -= tau * f[feature]

            bestCWeights[C] = {}
            for label in self.legalLabels:
                bestCWeights[C][label] = self.weights[label].copy()

            guesses = self.classify(validationData)
            correct = 0
            for i in range(len(validationLabels)):
                if guesses[i] == validationLabels[i]:
                    correct += 1

            cAccuracies[C] = correct

        bestC = max(cAccuracies, key=cAccuracies.get) 
        self.weights = bestCWeights[bestC]
        

    def classify(self, data ):
        """
        Classifies each datum as the label that most closely matches the prototype vector
        for that label.  See the project description for details.

        Recall that a datum is a util.counter...
        """
        guesses = []
        for datum in data:
            vectors = util.Counter()
            for l in self.legalLabels:
                vectors[l] = self.weights[l] * datum
            guesses.append(vectors.argMax())
        return guesses


    def findHighOddsFeatures(self, label1, label2):
        """
        Returns a list of the 100 features with the greatest difference in feature values
                         w_label1 - w_label2

        """
        featuresOdds = []
        
        "*** YOUR CODE HERE ***"
        weights1 = self.weights[label1]
        weights2 = self.weights[label2]

        differenceList = []

        for feature in weights1:
            difference = weights1[feature] - weights2.get(feature, 0)
            differenceList.append((feature, difference))

        for feature in weights2:
            if feature not in weights1:
                difference = 0 - weights2[feature]
                differenceList.append((feature, difference))

        differenceList.sort(key=lambda x: x[1], reverse=True)

        for i in range(min(100, len(differenceList))):
            featuresOdds.append(differenceList[i][0])

        return featuresOdds
