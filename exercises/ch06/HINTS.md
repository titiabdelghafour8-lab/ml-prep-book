# Hints for chapter 6

Read one hint, then try again for at least ten minutes.

## 6.1 On paper
1. (a) Write the error as one fraction over (a + lambda)^2, where a is the squared singular value, and differentiate it.
2. (b) The predictions depend only on the sum of the two weights. Fix that sum. How does each penalty split it?
3. (c) Both boxed errors of Section 6.3 contain the same unknown.

## 6.2 Leave one out
1. Let m be the prediction for row i of the model that never saw row i. Replace y_i by m and fit on all rows. What does that model predict for row i?
2. Predictions are linear in y: changing y_i by some amount changes the prediction of row i by h times that amount. Find h in the SVD.
3. Center x and y first. The mean of y is also computed from row i, so it adds something to h.

## 6.3 Online ridge
1. Which two quantities do you need to compute w? How does one new row change each of them?
2. The inverse of A + x x^T is the old inverse minus a multiple of q q^T, where q = A^-1 x. Find the multiple by checking the product.
3. Removing a row means adding -x x^T. Follow the signs.

## 6.4 Elastic net
1. Repeat the calculation of Section 6.5 for one coordinate. The new term is a square, so it joins the other square.
2. If your first row is not all zeros, compare your threshold with the largest |x_j . y|.
3. For the warm start, keep both w and the residual from one strength to the next.

## 6.5 Several classes
1. The gradient with respect to the scores is in Section 4.8. Then go back through x @ W + b.
2. scipy wants one flat vector. Pack W and b together, and unpack them inside the function.
3. If the gradient stays above the limit, look at the stopping options of L-BFGS-B: ftol, gtol and maxiter.

## 6.6 Broken tuning
1. Add 1000 to every target. What should change in the final model, and what should not?
2. Which rows did the final model learn from?
3. Put one huge value in x, in a row that is held out. Does the model of that fold change?

## 6.7 Features you never build
1. At the minimum, lam w = F^T (y - F w). What does that say about the form of w?
2. Put w = F^T a into that equation. The matrix that appears has N rows and N columns.
3. Expand (1 + u)^2, where u = x . x' is itself a sum.

## 6.8 On paper
1. (a) Write the odds among the examples you kept as a function of the true odds.
2. (b) What does the loss do when w goes to plus infinity, and to minus infinity? Which points are responsible?
3. (c) Set the gradient for each class to zero, then add the equations over the classes.

## Timed coding
1. `free_slots`: Sort by start. While you walk, remember the latest end so far, not the end of the previous booking.
2. `PromptCache`: You need a dictionary to find an entry, and an order that can be changed in O(1). `OrderedDict` has both. Keep the total size in a variable.
3. `longest_improvement`: For each length, remember the largest loss that can end a sequence of that length. In which order are these numbers? To recover the positions, store for each checkpoint the one before it.

## Stream challenge
1. Start with ridge, scaling and cross-validation. Watch for a column that never changes.
2. What does Section 6.6 say about the table with few useful features?
3. Let cross-validation compare everything: each penalty with each of its strengths. Build the list of strengths from the data: for lasso, start at the largest |x_j . y|.
