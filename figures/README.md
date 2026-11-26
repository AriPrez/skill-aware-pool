# figures

All made by `python scripts/13_figures.py` from the files in `results/`, as PNG (for viewing) and PDF (for the
poster and the report). The colours match the poster: light to dark blue for beginner to expert, pink for the
Set Transformer.

## example_table

The motivating example of the poster: on this test table the expert's shot (blue) goes in 13 % of the time for
a beginner, while the beginner's shot (light blue) works 94 % of the time for them.

![example_table](example_table.png)

## pilot_noise

How the skill levels were picked: success of the best shot as the aim noise grows (`01_pilot_noise.py`).

![pilot_noise](pilot_noise.png)

## training_loss

The loss every network minimises, and how it evolves during training. The shot head converges steadily to just
above the floor set by the label noise. The win head overfits: its validation loss climbs back above the base
rate (MLP and CNN up to 4.3) while its training loss keeps falling. The epoch with the lowest total validation
loss is the one kept.

![training_loss](training_loss.png)

## advice

Main result: success of the shot each method recommends, scored with 16 fresh replays on the 554 test tables.
Error bars: SD over 3 training seeds for the networks, SE over tables for the search and the heuristic.

![advice](advice.png)

## learning_curve

Advice success of the Set Transformer trained on 10, 25, 50 and 100 % of the training games.

![learning_curve](learning_curve.png)

## skill_matrix

A shooter (rows) follows advice computed for another skill (columns). In brackets, the points lost compared to
advice for their own skill.

![skill_matrix](skill_matrix.png)

## speed

Time per table on one CPU thread, against the 10 ms budget.

![speed](speed.png)
