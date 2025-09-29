# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    # done 9/27/2025 4:15 am
    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        # print(successorGameState)
        newPos = successorGameState.getPacmanPosition()
        # print(newPos)
        newFood = successorGameState.getFood()
        # print(newFood)
        newGhostStates = successorGameState.getGhostStates()
        # print(newGhostStates)
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]
        # print(newScaredTimes)

        "*** YOUR CODE HERE ***"
        # return successorGameState.getScore()
        score = successorGameState.getScore() # starting score

        """
        Award pacman for being closer to food, farther from ghost, and close to power up for score. 
        Could be more, consider later. 
        """

        foodList = newFood.asList()

        if foodList:
            leastDistance = min(manhattanDistance(newPos, food) for food in foodList)
            score += 60.0/(leastDistance + 1) # +1 incase leastDistance is 0, raises div by 0 error w/o
            # maybe add evaluation for when food is left behind -> consider if not passing later. 
            # pacman getting stuck when trying to eat food
        if newPos in foodList:
            score += 150

        score -= len(foodList) * 100

        for ghost, scaredTime in zip(newGhostStates, newScaredTimes):
            currGhostPos = ghost.getPosition()
            distFromGhost = manhattanDistance(newPos, currGhostPos) # good for score evaluations based on how close/far pacman is from ghost
            if scaredTime > 0:
                score += 20.0/(distFromGhost + 1)
            elif distFromGhost  >0:
                score -= 40.0/distFromGhost
        
        # not strong enough, will consider priority score to get capsules. 
        capsuleList = successorGameState.getCapsules()
        if capsuleList:
            minCapsuleDist = min(manhattanDistance(newPos, currCap) for currCap in capsuleList)
            score += 3.0/(minCapsuleDist + 1)
        
        # issue where pacman stays in the same position too long where pacman could have moved safely. prevents backtracking to already visited prev position.
        oldPos = currentGameState.getPacmanPosition()
        if newPos == oldPos:
            score -= 10

        oldPrevPos = getattr(currentGameState, "prevPos", None)
        if oldPrevPos is not None and newPos == oldPrevPos:
            score -= 7

        successorGameState.prevPos = oldPos

        return score







def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

# Done 9/27/2025 3:10 PM
class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        # util.raiseNotDefined()
        from game import Directions
        numAgents = gameState.getNumAgents()

        # defining out minimax method/algorithm
        def minimaxDFS(state, depth, agentIdx):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None

            actions = state.getLegalActions(agentIdx)

            if actions is None:
                return self.evaluationFunction(state, None)
        
            # our max is pacman/min is ghost(s)

            if agentIdx == 0:
                topScore = float("-inf")
                bestAction = None
                nextAgent = 1

                for action in actions:
                    successor = state.generateSuccessor(agentIdx, action)
                    score, _ = minimaxDFS(successor, depth, nextAgent)
                    if score > topScore:
                        topScore = score
                        bestAction = action
                return topScore, bestAction
            
            else: 
                topScore = float("inf")
                bestAction = None
                nextAgent = agentIdx + 1
                nextDepth = depth

                if nextAgent >= numAgents:
                    nextAgent = 0
                    nextDepth = depth + 1

                for action in actions:
                    successor = state.generateSuccessor(agentIdx, action)
                    score, _ = minimaxDFS(successor, nextDepth, nextAgent)
                    if score < topScore:
                        topScore = score
                        bestAction = action
                return topScore, bestAction
                
        _, action = minimaxDFS(gameState, 0, 0)
            
        return action




# Done 9/28/2025 2:18 AM
class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState): 
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        # util.raiseNotDefined()
        # general idea is that code should be similar to minimax code above, still requires recursively traveling
        # through a tree, but, includes alpha-beta pruning feature to speed up search and look at less leaves/branches/possibilities. 
        numAgents = gameState.getNumAgents()
        def alphaBetaDFS(state, depth, agentIdx, alpha, beta):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None
            
            actions = state.getLegalActions(agentIdx)

            if actions is None:
                return self.evaluationFunction(state), None
            
            # our max is pacman/min is ghost(s)

            if agentIdx == 0:
                topScore = float("-inf")
                bestAction = None
                nextAgent = 1

                # reuse for loop logic
                for action in actions:
                        successor = state.generateSuccessor(agentIdx, action)
                        score, _ = alphaBetaDFS(successor, depth, nextAgent, alpha, beta)
                        if score > topScore:
                            topScore = score
                            bestAction = action
                
                        # small change, include actual pruning mechanic of algorithm
                        alpha = max(alpha, topScore)
                        if beta < alpha:
                            break

                return topScore, bestAction
        
            else: 
                topScore = float("inf")
                bestAction = None
                nextAgent = agentIdx + 1
                nextDepth = depth

                if nextAgent >= numAgents:
                    nextAgent = 0
                    nextDepth = depth + 1

                for action in actions:
                    successor = state.generateSuccessor(agentIdx, action)
                    score, _ = alphaBetaDFS(successor, nextDepth, nextAgent, alpha, beta)
                    if score < topScore:
                        topScore = score
                        bestAction = action

                    beta = min(beta, topScore)
                    if beta < alpha:
                        break

                return topScore, bestAction
        
        _, action = alphaBetaDFS(gameState, 0, 0, float("-inf"), float("inf"))
            
        return action



# Done 9/28/2025 11:14 PM
class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        # util.raiseNotDefined()
        # from desc, code format similar for minimax but pacman/ghost turn behavior slightly different, no longer utilize alpha-beta. 
        numAgents = gameState.getNumAgents()
        def expectimaxDFS(state, depth, agentIdx):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None
            
            actions = state.getLegalActions(agentIdx)

            if actions is None:
                return self.evaluationFunction(state), None
            
            if agentIdx == 0:
                topScore = float("-inf")
                bestAction = None

                # pacman stays same (root)
                for action in actions:
                        successor = state.generateSuccessor(agentIdx, action)
                        score, _ = expectimaxDFS(successor, depth, 1)
                        if score > topScore:
                            topScore = score
                            bestAction = action
                
                return topScore, bestAction

            # adding value, shouldn't utilize actions by ghosts
            # general idea to have pacman choose based on highest probability based score, considers a certain action based on score.
            # taking into account expected value --> summation of probability * function value
            else: 
                topScore = 0 
                probability = 1.0/len(actions)
                nextAgent = agentIdx + 1
                nextDepth = depth

                if nextAgent >= numAgents:
                    nextAgent = 0
                    nextDepth = depth + 1

                for action in actions:
                    successor = state.generateSuccessor(agentIdx, action)
                    score, _ = expectimaxDFS(successor, nextDepth, nextAgent)
                    topScore += probability * score

                return topScore, None # no action
        
        _, action = expectimaxDFS(gameState, 0, 0)
            
        return action
        # python pacman.py -p AlphaBetaAgent -l trappedClassic -a depth=3 -q -n 10
        # python pacman.py -p ExpectimaxAgent -l trappedClassic -a depth=3 -q -n 10

# Done 9/29/2025 1:22 AM
def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <Going to of course be using score, so current score with gameState.getScore(). I want 
    to use food for part of my evaluation, the two most applicable ways being through distance (closer the higher the score) and also number of food
    left(the less the higher the score). I will also consider a third thing for my eval score, which is the ghost distance (closer is lower score, 
    farther results in higher score.) I'll also utilize the capsule distance, which is higher the closer pacman is, though it may not
    be necessary or useful because I've found sometimes pacman over prioritizing the capsule and killing the ghost rather than just getting
    the food has sometimes compromised the agent from winning or feels needless as pacman would have won regardless, but will implement
    just to see how it goes. I think ill make it so that pacman will get capsule but only eats ghost if ghost are within certain distance of pacman, else, 
    prioritize eating as much of the pellets as possible within that time frame -> a lot of score value tuning as well.>
    """
    "*** YOUR CODE HERE ***"
    # util.raiseNotDefined()
    score = currentGameState.getScore()
    currPos = currentGameState.getPacmanPosition()
    foodList = currentGameState.getFood().asList()
    capsules = currentGameState.getCapsules()
    ghostStates = currentGameState.getGhostStates()

    # food eval section
    if foodList:
        foodDistances = [manhattanDistance(currPos, food) for food in foodList]
        closestfood = min(foodDistances)
        farthestFood = max(foodDistances)
        score += 2.0/(closestfood + 1) # +1 to avoid div by 0
        score -= 1.0 * farthestFood

    
    # capsule eval section
    if capsules:
        capsuleDistance = [manhattanDistance(currPos, capsule) for capsule in capsules]
        closestCapsule = min(capsuleDistance)
        score += 200.0/(closestCapsule + 1)
        

    # ghost eval section
    for ghost in ghostStates:
        ghostDistance = manhattanDistance(currPos, ghost.getPosition())
        if ghostDistance > 0:
            if ghost.scaredTimer > 1: 
                score += 200/(ghostDistance + 1)
            else:
                score -= 50.0/ghostDistance
                    
    # python pacman.py -l smallClassic -p ExpectimaxAgent -a evalFn=better -n 10 
    
    return score

# Abbreviation
better = betterEvaluationFunction
