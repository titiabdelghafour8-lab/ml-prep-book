# Project A, stage 1: hints

Work for 30 minutes before you open one. The first hint of each list is small, the last one almost gives the idea away. None of them contains code to copy.

## 1. The loader

1. Print the first three rows and the last header before you write anything. Which row holds the headers? Which month comes first?
2. Do not parse the month with a date library. Twelve French short names and a four-digit year are a small dictionary.
3. Choose one shape and keep it: a dictionary from (city, product code, month) to a number is enough for the whole project. Store the month so that sorting it gives time order.

## 2. The questions

1. Write one function per type. Each returns one question or nothing. The main loop asks again when it gets nothing.
2. Pass the random generator to these functions instead of creating one inside. Then one seed decides the whole file (Section 1.8).
3. For `missing`, you know what the table shows. Choose a city or a month that exists in the data and that the table leaves out.
4. If too many answers are 0.0, reject the table, not the answer. A table in which the numbers of the chosen city hardly ever change gives no good question of any type.

## 3. The runner

1. Start with one question and print everything that comes back. Then five. Only then 200.
2. Append each result to the file as soon as you have it. To continue after a crash, read the ids that are already there and skip them.
3. If an answer stops in the middle of a sentence, look at `done_reason`. If it is `length`, the model had no room left.

## 4. The scorer

1. Write the table of cases from the brief as tests first, and let them all fail.
2. Split the work in two: one function finds the final answer in the text, the other compares it with the truth. Most mistakes are in the first one, and now you can test it alone.
3. Take the last line that announces an answer, not the first. Models sometimes announce one, then correct themselves.
4. For accents, look up `unicodedata.normalize` in the Python documentation, and print what the form `NFD` does to "Fès".

## 5. Reading the mistakes

1. Cover the model's answer. Solve the question yourself from the context. Then compare three answers: yours, the file's, the model's.
2. If two types have very different scores, compare one mistake from each side by side. What does the hard type ask for that the easy one does not?
