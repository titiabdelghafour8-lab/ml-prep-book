# Hints for chapter 13

Read one hint, then try again for at least ten minutes.

## 13.1 On paper
1. (a) The strides of `m` are (4, 1). Which steps take you down one column?
2. (a) A list of row numbers can be any list. Can strides describe it?
3. (b) `a.detach()` is a fixed number for the way back. Which number?
4. (c) First compute the new `w`. Then think about what `backward()` does with an old `.grad`.

## 13.2 Modules
1. What exactly do you assign to `self`: a `Parameter`, or the result of a calculation with one?
2. A table can be indexed with a whole array of numbers.
3. For the tied model, do not make a second parameter. Use the first one again.

## 13.3 Evaluation
1. A mean of means is wrong when the last batch is smaller. What can you add up instead?
2. `model.training` is one flag. How many flags does a model with parts have?
3. Which Python statement runs its block also after an exception?

## 13.4 Repair
1. Do not read first. Count the parameters of a `Net` and compare with your own calculation.
2. Call the model twice on the same input, in both modes.
3. Make one step by hand and compare. Then make a second one.
4. What does `step` return, and what does its first line promise?

## 13.5 A large step
1. Write the loss of the large batch as one fraction. What is its denominator?
2. Which part of the fraction can you compute before the first forward pass?
3. `backward()` adds. Use it.

## 13.6 Padding
1. How long is the target of a name with n characters?
2. The end mark and the filling are both 0 in the input. Are they the same in the target?

## 13.8 Your own operation
1. The gradient is in Section 4.8. Which array does it need?
2. Subtract the largest score of each row first. Which quantity do you need for the loss, and which for the way back?
3. `ctx.save_for_backward(a, b)` keeps tensors in `forward`. In `backward`, `a, b = ctx.saved_tensors` gives them back.
4. What happens to a saved tensor if you change it in `backward`?

## Challenge
1. `vars(self)` gives the attributes in the order in which they were set.
2. To know whether you have seen a tensor already, compare objects, not numbers.
3. Changing a weight in place must not be recorded.

## Timed coding
1. Memory: keep the free gaps in a sorted list. Giving a block back can touch the gap before it and the gap behind it.
2. Peak: only births and deaths change the number. What comes first when both happen at the same time?
3. Strides: when can two neighbouring axes be seen as one long axis? Start with the last axis.
