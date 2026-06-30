# valueIterationAgents.py
# -----------------------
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


import mdp, util

from learningAgents import ValueEstimationAgent


class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        """Batch VI: each sweep reads only the previous iteration's values."""
        allStates = self.mdp.getStates()
        for _ in range(self.iterations):
            nextLayer = util.Counter()
            for worldState in allStates:
                if self.mdp.isTerminal(worldState):
                    nextLayer[worldState] = 0.0
                    continue
                legalMoves = self.mdp.getPossibleActions(worldState)
                if not legalMoves:
                    nextLayer[worldState] = 0.0
                    continue
                # Bellman backup from frozen prior vector (not in-place).
                qScores = [self.computeQValueFromValues(worldState, move) for move in legalMoves]
                nextLayer[worldState] = max(qScores)
            self.values = nextLayer

    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]

    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        bellmanSum = 0.0
        for successorState, transitionProb in self.mdp.getTransitionStatesAndProbs(state, action):
            immediateReward = self.mdp.getReward(state, action, successorState)
            bellmanSum += transitionProb * (
                immediateReward + self.discount * self.values[successorState]
            )
        return bellmanSum

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        legalMoves = self.mdp.getPossibleActions(state)
        if not legalMoves:
            return None
        # Argmax via key= avoids duplicating Q computation in a separate loop.
        return max(
            legalMoves,
            key=lambda move: self.computeQValueFromValues(state, move),
        )

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)

class AsynchronousValueIterationAgent(ValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        An AsynchronousValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs cyclic value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 1000):
        """
          Your cyclic value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy. Each iteration
          updates the value of only one state, which cycles through
          the states list. If the chosen state is terminal, nothing
          happens in that iteration.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state)
              mdp.isTerminal(state)
        """
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        stateRoster = self.mdp.getStates()
        rosterSize = len(stateRoster)
        if rosterSize == 0:
            return
        for sweepIndex in range(self.iterations):
            worldState = stateRoster[sweepIndex % rosterSize]
            if self.mdp.isTerminal(worldState):
                continue
            legalMoves = self.mdp.getPossibleActions(worldState)
            if not legalMoves:
                continue
            qScores = [self.computeQValueFromValues(worldState, move) for move in legalMoves]
            self.values[worldState] = max(qScores)

class PrioritizedSweepingValueIterationAgent(AsynchronousValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A PrioritizedSweepingValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs prioritized sweeping value iteration
        for a given number of iterations using the supplied parameters.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100, theta = 1e-5):
        """
          Your prioritized sweeping value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy.
        """
        self.theta = theta
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        predecessorMap = {worldState: set() for worldState in self.mdp.getStates()}

        for worldState in self.mdp.getStates():
            if self.mdp.isTerminal(worldState):
                continue
            for move in self.mdp.getPossibleActions(worldState):
                for successorState, transitionProb in self.mdp.getTransitionStatesAndProbs(worldState, move):
                    if transitionProb > 0:
                        predecessorMap[successorState].add(worldState)

        updateQueue = util.PriorityQueue()
        for worldState in self.mdp.getStates():
            if self.mdp.isTerminal(worldState):
                continue
            legalMoves = self.mdp.getPossibleActions(worldState)
            if not legalMoves:
                continue
            bestQ = max(self.computeQValueFromValues(worldState, move) for move in legalMoves)
            priorityBump = -abs(self.values[worldState] - bestQ)
            updateQueue.update(worldState, priorityBump)

        for _ in range(self.iterations):
            if updateQueue.isEmpty():
                break
            focusState = updateQueue.pop()
            if not self.mdp.isTerminal(focusState):
                legalMoves = self.mdp.getPossibleActions(focusState)
                if legalMoves:
                    self.values[focusState] = max(
                        self.computeQValueFromValues(focusState, move) for move in legalMoves
                    )

            for parentState in predecessorMap[focusState]:
                if self.mdp.isTerminal(parentState):
                    continue
                legalMoves = self.mdp.getPossibleActions(parentState)
                if not legalMoves:
                    continue
                bestQ = max(self.computeQValueFromValues(parentState, move) for move in legalMoves)
                residual = abs(self.values[parentState] - bestQ)
                if residual > self.theta:
                    updateQueue.update(parentState, -residual)
