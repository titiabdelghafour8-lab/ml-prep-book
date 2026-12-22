# Project A, stage 3: hints

Work for 30 minutes before you open one. The first hint of each list is small, the last one almost gives the idea away. None of them contains code to copy.

## 1. Choosing the mistake

1. Which of your stage-2 disagreement causes belongs to the system you would ship? Count only its wrong answers on the original mix.
2. If that cause vanished completely, how many more questions out of 200 would be right? Turn that into points, then into the number of sealed questions it would move.
3. Put the ceiling next to the gain that your sealed set can see (stage 2, Step 7). If the ceiling is smaller, what can the sealed run still tell you, and what can it never tell you?

## 2. Developing the fix

1. Read five wrong answers of your chosen kind from the end. At which line does the answer go wrong, and what would the model have needed to write there instead?
2. Your fix should reach that line in every question type, not only in the one you chose. Which other type could it harm? Find out on the development questions, not later.
3. Every time a program prints a score for a version, you have looked. How can the program that prints the score also write the look, so that you cannot forget one?
4. If your fix makes code do part of the work, write one sentence that names the new system. Would your stage-2 comparison still describe it?

## 3. The plan

1. Which number decides, and which numbers only describe? Write the deciding one first.
2. Your rule needs a threshold. What would a gain of exactly that size be worth to a user, and how would you explain a gain just below it?
3. Write down now what you will do if the fix is worse, if the interval crosses 0, and if more answers are cut. Which of the three is the hardest to accept after the fact?
4. How can a reader who was not in the room see that the plan existed before the result? What does Git record that a date in the file does not?

## 4. The sealed run

1. What must be identical between the two runs, apart from the one thing you changed? Check each before you start, not after.
2. Which file do you fingerprint, when, and where do the two fingerprints go?
3. The first run is done, and you are curious. What would you learn by scoring it alone now, and what could that knowledge change?
4. Your clone of the repository gives a different SHA-256 for the sealed file. Nothing was edited. What did Git do to the bytes, and how do you tell it not to?

## 5. The analysis

1. The total, the five slices and the slice that you named: which one may you write as a finding, and which ones only as questions?
2. Your expected slice moved a lot and the total moved little. How can both be true? Count the questions in each.
3. The fix lost some questions that the baseline had right. Read them before the ones it won. Are they the same mistake in a new place, a new mistake, or chance?
4. Rescore both sealed runs from the saved text, from an empty results folder. If one number changes, which of your files can you still trust?

## 6. Shipping

1. A stranger has your repository, Python and Docker, but not your laptop, your model or your GPU. Which part of the comparison can they rerun, and which part must they take from your files?
2. Your container should print the same numbers as your report. Which file must it read, and which must it never need?
3. The post has room for one failure. Which one would teach a reader the most about evaluations, not about your prompt?
