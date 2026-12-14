/**
 * Training: the loop that shows a network its examples, again and again,
 * and changes the weights until the predictions are good enough.
 *
 * <p>Every network has a {@link BackpropagationTrainer}, which you get
 * with {@code net.getTrainer()}. Set the options on it, then call
 * {@code net.train(trainingSet)}. One pass over all the examples is an
 * <a href="https://www.deepnetts.com/cookbook/glossary/#epoch">epoch</a>; for each example the trainer runs the
 * network forward, computes the error with the loss function, runs
 * <a href="https://www.deepnetts.com/cookbook/glossary/#backpropagation">backpropagation</a> and changes the
 * weights.
 *
 * <pre>{@code
 * net.getTrainer()
 *    .setStopEpochs(200)          // at most 200 epochs
 *    .setStopError(0)             // don't stop early because of the loss
 *    .setLearningRate(0.01f)
 *    .setOptimizer(OptimizerType.ADAM)
 *    .setEarlyStopping(true);     // stop when the loss stops improving
 * net.getTrainer().addListener(event -> {
 *     if (event.getType() == TrainingEvent.Type.EPOCH_FINISHED) {
 *         System.out.println(event.getSource().getTrainingLoss());
 *     }
 * });
 * net.train(trainingSet);
 * }</pre>
 *
 * <p>Three things to know:
 * <ul>
 *   <li><b>Training stops at the first of four conditions:</b> the
 *       maximum number of epochs (default 100,000), a loss at or below the
 *       stop error (default 0.01), a training accuracy at or above the
 *       stop accuracy (default 1.0, which is 100%), or early stopping. The
 *       default stop error can end regression training after one or two
 *       epochs; set it to 0 to rely on the other conditions.
 *   <li><b>Batch mode follows the data, not the trainer's setting.</b> If
 *       the targets are {@code Tensor2D} (one column per sample), the
 *       trainer trains in batches of that many samples; otherwise one
 *       sample at a time.
 *   <li><b>Some settings stay with the trainer between calls to
 *       {@code train}</b>: the validation set, the regularization and
 *       dropout of the layers, and the early stopping counters. Create a
 *       new network to start over cleanly.
 * </ul>
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#training">Glossary: training</a>
 * @since 4.0.0
 */
package deepnetts.net.train;
