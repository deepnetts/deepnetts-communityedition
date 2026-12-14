/**
 * Automatic model search: trains one network for every combination of
 * <a href="https://www.deepnetts.com/cookbook/glossary/#hyperparameter">hyperparameter</a> values and keeps the
 * test results.
 *
 * <p>You list the values to try for each hyperparameter, a factory turns
 * each combination into a fresh network, and the search trains it on the
 * training set and evaluates it on the test set. Comparing the results
 * shows which settings work best for your data.
 * <table class="striped">
 * <caption>Classes</caption>
 * <thead><tr><th scope="col">Class</th><th scope="col">Role</th></tr></thead>
 * <tbody>
 * <tr><th scope="row">{@link HyperParameterSearch}</th>
 * <td>Runs the search; the class you use</td></tr>
 * <tr><th scope="row">{@link Range}</th>
 * <td>Numbers from min to max in steps</td></tr>
 * <tr><th scope="row">{@link FeedForwardNetworkFactory}</th>
 * <td>Builds a feed-forward network from one combination</td></tr>
 * <tr><th scope="row">{@link NetworkFactory}</th>
 * <td>Interface for your own factory</td></tr>
 * <tr><th scope="row">{@link Parameters}</th>
 * <td>The values to try, the combinations, and the names the factory
 * reads</td></tr>
 * <tr><th scope="row">{@link Parameter}</th>
 * <td>One name with its values</td></tr>
 * <tr><th scope="row">{@link SearchStrategy}</th>
 * <td>Names of search strategies; not used yet</td></tr>
 * </tbody>
 * </table>
 *
 * <p>Example: two hidden-layer widths times three learning rates gives
 * six trainings; then build the best network again.
 * <pre>{@code
 * FeedForwardNetworkFactory factory = new FeedForwardNetworkFactory();
 * factory.setNumInputs(4);
 * factory.setNumOutputs(3);
 * factory.setOutputActivation(ActivationType.SOFTMAX);
 * factory.setLossType(LossType.CROSS_ENTROPY);
 *
 * HyperParameterSearch search = new HyperParameterSearch()
 *         .trainingSet(split.getTrainingSet())
 *         .testSet(split.getTestSet())
 *         .evaluator(new ClassifierEvaluator())
 *         .networkFactory(factory)
 *         .paramValue(Parameters.HIDDEN_LAYERS, 1)
 *         .paramRange("hiddenLayer_1", Range.of(4, 8, 4))
 *         .paramRange(Parameters.LEARNING_RATE, Range.of(0.01f, 0.03f, 0.01f))
 *         .paramValue(Parameters.STOP_EPOCHS, 20)
 *         .paramValue(Parameters.MAX_ERROR, 0.0f);
 * search.run();                                   // 2 x 3 = 6 trainings
 *
 * TrainingResult best = null;
 * for (TrainingResult r : search.getResults()) {
 *     float acc = r.getEvaluationMetrics().get(EvaluationMetrics.ACCURACY);
 *     if (best == null || acc > best.getEvaluationMetrics()
 *             .get(EvaluationMetrics.ACCURACY)) {
 *         best = r;
 *     }
 * }
 * FeedForwardNetwork net = factory.createNeuralNetwork(best.getProperties());
 * net.train(split.getTrainingSet());              // train the winner again
 * }</pre>
 *
 * <p>Three things to know:
 * <ul>
 * <li>Only grid search works: every combination is trained. The number of
 * trainings is the product of the value counts, so keep the lists
 * short.</li>
 * <li>The search does not keep any network; pick the best
 * {@link deepnetts.net.train.TrainingResult} yourself and build it again,
 * as above.</li>
 * <li>Range values must all be {@code int} or all {@code float}
 * ({@code 0.01f}, not {@code 0.01}) and need a step; otherwise the
 * parameter is silently left out.</li>
 * </ul>
 *
 * @since 4.0.0
 */
package deepnetts.automl;
