# Examples
Here, some examples demonstrating different use cases of `MultiScorer` are show.  
For the exact documentation see **Documentation** Wiki page.

For all examples below let's assume that the following code is proceeding them:
```python
import numpy as np
from sklearn import datasets
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import *

digits = datasets.load_digits()
X = digits.data
y = digits.target

clf = BernoulliNB()

...
```
------
1. ## Getting results from all folds for multiple metrics:
In this example, we will demonstrating how to process the results from all folds and from all metrics.

-------
First, we will start by **defining a multiscorer instance**:
```python
...
from multiscorer import MultiScorer

scorer = MultiScorer({
	'accuracy' : (accuracy_score,  {}),
	'precision': (precision_score,{'average': 'macro'}),
	'recall'   : (recall_score,   {'average': 'macro'}),
	'AUC'      : (auc,             {'reorder': True}),
	'F-measure': (f1_score,        {'average': 'macro'})
})
...
```
What we pass as an argument in the `__init__()` method is actually a simple Python `dict`. The dict itself should have as keys human readable names for the metrics to be used. The names are only for convenience and do not affect the behavior of the scorer.

For each key, a `tuple` value is expected. The first item should be the metric function itself, and the second argument should be a dictionary containing any arguments the function is expecting (to be passed as `**kwargs`). Use an empty `dict` if the function requires no arguments.

**Note**: *The tuples actually have the same form as a signature of _sklearn_'s `make_scorer()` function, which is to be expected, as this module is something like a decorator of that function.*

-----
Now let us perform **cross validation**:
```python
...
cross_val_score(clf, X, y, scoring=scorer, cv=10)
...
```
You may notice, that while `cross_val_score` typically returns a list as a result, that result is actually no longer valid when using MultiScorer and should be ignored. Continue this example to see how to get and parse the actual results.

-----
In order to **get all scores and parse** them:
```python
...
results = scorer.get_results()

for metric_name in results.keys():
	average_metric_score = np.average(results[metric_name])
	if metric_name == 'AUC':
		print('Average AUC score : %d' % (average_metric_score))
	else:
		print('Average %s score :  %.3f' % (metric_name, average_metric_score))

```
The **output** will be the following:
```
Average recall score :  0.793
Average AUC score : 44
Average F-measure score :  0.791
Average precision score :  0.817
Average accuracy score :  0.790
```
**Note**: As you can see, we parse slightly different the result of `auc` metric, because its result is an integer, rather than a float number. This was done in order to demonstrate that MultiScorer is not affected by the type of return value of the metrics used. Rather, it is client code's responsibility to parse the results accordingly.

------
2. ## Handling different fold results separately.  
In this example, we aim to print results for all metrics fold after fold. The first steps (creating the scorer and performing cross validation) are exactly as before.

-----
In order to get the results per fold:
```python
...
for fold_number in range(1, 10+1):
	fold_results = scorer.get_results(fold=fold_number)

	print('Fold %d:' %(fold_number))
	for metric_name in fold_results.keys():
		print(' %s : %f' % (metric_name, fold_results[metric_name]) )
```
The **output** now will be:
```
~~~~~
```