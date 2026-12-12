"""Stream challenge: a spam filter from Bayes' rule. 25 minutes, no AI, no notes.

Naive Bayes assumes that, given the class, the words of a message are independent.
"""


class NaiveBayes:
    def fit(self, messages, labels):
        """messages: list of lists of words. labels: list of class names. Return self.

        P(word | class) = (count of word in class + 1) / (words in class + vocabulary size).
        """
        raise NotImplementedError

    def predict_proba(self, message):
        """Return {class: probability}. Skip words never seen in training.

        It must work for messages of 10,000 words.
        """
        raise NotImplementedError
