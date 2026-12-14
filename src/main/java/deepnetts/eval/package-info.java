/**
 * Evaluation: measuring how good a trained network's predictions are, on
 * examples it has not seen (the <a href="https://www.deepnetts.com/cookbook/glossary/#test-set">test set</a>).
 *
 * <table class="striped">
 * <caption>Classes in this package</caption>
 * <thead><tr><th scope="col">Class</th><th scope="col">Use it
 * for</th></tr></thead>
 * <tbody>
 * <tr><th scope="row">{@link Evaluators}</th>
 * <td>one call to evaluate a classifier or a regression network</td></tr>
 * <tr><th scope="row">{@link ClassifierEvaluator}</th>
 * <td>classifiers, when you also want the confusion matrix or the
 * metrics of each class</td></tr>
 * <tr><th scope="row">{@link ConfusionMatrix}</th>
 * <td>counts of actual class against predicted class</td></tr>
 * <tr><th scope="row">{@link ClassificationMetrics}</th>
 * <td>accuracy, precision, recall, F1 score and more</td></tr>
 * <tr><th scope="row">{@link RegresionEvaluator},
 * {@link RegressionMetrics}</th>
 * <td>regression: MSE, RMSE, MAE, R squared</td></tr>
 * </tbody>
 * </table>
 *
 * <pre>{@code
 * ClassifierEvaluator evaluator = new ClassifierEvaluator();
 * evaluator.evaluate(net, testSet);
 * ConfusionMatrix cm = evaluator.getConfusionMatrix();
 * System.out.println(cm);
 *
 * int correct = 0;                     // the share of correct predictions
 * for (int i = 0; i < cm.getClassCount(); i++) {
 *     correct += cm.get(i, i);
 * }
 * float accuracy = (float) correct / cm.getTotalItems();
 * }</pre>
 *
 * <p>Three things to know:
 * <ul>
 *   <li><b>With more than two classes, "accuracy" is not the share of
 *       correct predictions.</b> The evaluator's {@code ACCURACY} value
 *       (also what {@code net.test(...)} and the trainer report) is the
 *       average over the classes of TP / (TP + FP + FN). Compute the real
 *       accuracy from the confusion matrix, as above.
 *   <li><b>Classes come from the data set's target column names</b>, so
 *       the test set needs them. One target column means a binary
 *       classifier with a threshold of 0.5.
 *   <li><b>A metric whose denominator is 0 is {@code NaN}</b>, for example
 *       the precision of a class that is never predicted, and one
 *       {@code NaN} makes every average {@code NaN}.
 * </ul>
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#evaluation">Glossary: evaluation</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#confusion-matrix">Glossary: confusion matrix</a>
 * @since 4.0.0
 */
package deepnetts.eval;
