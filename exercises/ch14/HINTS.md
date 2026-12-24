# Hints for chapter 14

Read one hint, then try again for at least ten minutes.

## 14.1 On paper
1. (a) By what factor does one layer change the variance? What happens to a factor after ten layers?
2. (b) The mean of the batch is 4. The running averages start at 0 and 1, and move only a tenth of the way.
3. (c) Each output has only two possible values. Write them down with their chances.
4. (d) What is the derivative of h + f(h)?

## 14.2 The right start for any activation
1. Section 14.3 replaces the input of a unit by one normal number. How large is it, for a given gain?
2. A mean over a normal number is a sum over many points, each with its weight. No random numbers are needed. Many evenly spaced points between -10 and 10 also work, with the height of the bell curve as weight.
3. The output grows with the gain. So you can halve an interval again and again.

## 14.3 Normalization
1. Which axis disappears when you take the mean in batch norm? Which one in layer norm?
2. There are two variances. The batch is normalized with the one divided by N.
3. What registers a tensor that is saved and moved, but not trained? See Section 13.4.
4. In training, the gradient goes through the mean and the variance. It must not go into the running averages.

## 14.4 The size of a step
1. The step changes the weights in place. What does your copy from before point to?
2. How do you treat a matrix that was all zeros?

## 14.5 Stop in time
1. What does `state_dict()` give you: numbers, or a view of living weights?
2. Compare the number of the part with the number of the best part.
3. What does `nan < best` give? And what is `best` at the start?

## 14.6 Two groups
1. The name of a parameter does not say which kind of layer it belongs to. `model.modules()` does.
2. A matrix that is used twice is one object. Compare objects, not numbers.

## 14.7 On paper
1. (3) Which parts of the program does a loss on fixed names need, and which not?
2. (5) What was the same for both networks, and should it be?

## 14.8 Sixteen bits
1. What do the old gradients do if you forget them?
2. Look at all gradients before you change any weight.
3. "In a row": what happens to the counter after a bad step?

## Challenge
1. First print the size of the signal and of the gradient after each layer, before any training.
2. If every layer adds something of size 1 to a sum, how large is the sum after 30 layers?

## Timed coding
1. Files: a file can stay for two reasons. Keep the two apart.
2. Flatten: a stack gives back the last thing first. In which order must you put things on it?
3. Flat stretch: when the right end moves on, the left end never moves back. How do you know the largest value of a moving window?
