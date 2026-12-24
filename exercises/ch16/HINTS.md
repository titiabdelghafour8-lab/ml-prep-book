# Hints for chapter 16

Read one hint, then try again for at least ten minutes.

## 16.1 On paper
1. (a) Write down one output of each layer, and count the inputs that it multiplies.
2. (b) Start with one output of the last layer and go down. How many places does it need in the layer below?
3. (c) Near 0, the slope of tanh is 1. What does each step do to a gradient, and how often does it do it?
4. (d) If all vectors are equal, all scores in a row are equal. What does the softmax give?

## 16.2 How far it sees
1. Think of two neighbours in the middle of the stack. How far apart are they in the input?
2. The logarithm of 125 with base 5 is not exactly 3 on a computer. Do you need a logarithm?

## 16.3 Through time
1. Write the network for three places without a loop. How often does `W` stand there?
2. The gradient of one state has two sources. Which one is given, and which one comes from the next place?
3. Which "earlier state" does the first place use?

## 16.4 Gates
1. First write it for rows of equal length.
2. What should happen to the state of a row that has already ended?
3. `nan * 0` is `nan`, and this is true on the way back too. So replace the bad numbers before you compute with them.

## 16.5 Groups
1. Make a table that says for each pair if it is a partner. The diagonal is special in two ways.
2. Which function gives the logarithm of a sum of exponentials without overflow?
3. A row without a partner would divide by 0. Choose the rows first, then divide.

## 16.6 Repair
1. Read the test names from top to bottom. Each error makes at least one of the first three red.
2. What is the length of each output row?
3. With which row does a search always find itself?

## 16.7 Choose the architecture
1. For each case ask: what can I move, swap or turn without changing the answer?

## 16.8 One at a time
1. For the newest place, which earlier inputs does a layer with gap 4 need? Were they computed before?
2. Each layer needs its own memory. How long is it?

## Challenge
1. A model that has never seen a signal in the second half must not know in which half it is looking.
2. Which layer from this chapter gives the same answer everywhere? Build it from allowed parts: `unfold` gives all windows.
3. The answer is one label for the whole row. How do you get from 58 windows to one answer, without learning the place?
