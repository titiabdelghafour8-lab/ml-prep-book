# Hints for chapter 15

Read one hint, then try again for at least ten minutes.

## 15.1 On paper
1. (a) One number uses only the count of the classes. The other uses their shares.
2. (b) Treat A and B alone. What is the best answer for A, and what does it cost for each of the four targets?
3. (c) A mean of squares is the variance plus the square of the mean difference.
4. (d) Which chances from the model are best for the right class? Put exactly these numbers into a softmax.

## 15.2 Influence
1. How many passes forward do you need for N examples?
2. What must be equal in all passes, so that dropout gives the same result?
3. A pass in training mode changes something in batch normalization. When do you put it back: once, or after each pass?

## 15.3 Idle weights
1. How do you find out to which group a weight belongs? Two weights can have equal values, so compare the objects.
2. `torch.autograd.grad` gives gradients without touching `.grad`. What does it do with a weight that is not used?
3. The order of the reasons decides. Which of them can you know without any gradient?

## 15.4 Looking ahead
1. The gradient of one output place with respect to the whole input has a value for every place. Which must be 0?
2. If the outputs of one place always have the same sum, what is the gradient of this sum? How can you avoid this case?
3. Why is it not enough to look at the first example?

## 15.5 Repair
1. Print the shape of the prediction and of the difference, before the mean.
2. Ask for the price of one single flat. Which numbers does the scaling use?
3. What does the optimizer see in `.grad` at the moment of its step?
4. Count the flats that go through the model in one pass. Then compute the error with two sizes of the batch.

## 15.6 Better, or lucky?
1. Which seeds may you use? And what does a run with nan tell you?
2. n appears in two places of the condition. So try the numbers one after the other.

## 15.7 On paper
1. (1) Compute the two landmarks.
2. (3) Why is the lowest possible loss not 0 here? What must the model know to go below it?
3. (4) Two questions: is there a gain, and from which change?

## 15.8 First difference
1. A hook gets the output of its module. In which order do hooks run, if a module contains others?
2. Store a list, not a dict: a module can run twice.
3. nan is not equal to nan. `torch.allclose` has an argument for this.

## Challenge 15
1. For each of the five methods, write down what it promises. Then test the promise, not the errors that you know.
2. How many rows should there be? Does every one of them have the same chance?
3. A model has two modes. Did you look at both?
4. For the evaluation, compute the same number yourself, in the simplest way.

## Timed problems
- **First bad version:** keep one version that is surely good and one that is surely bad.
- **Spikes:** the window changes by one value in and one value out. How do you keep it sorted?
- **Settings:** collect the keys of both sides first. What does Python say about `True == 1`?
