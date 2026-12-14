/**
 * Loss functions: they measure how wrong a network's predictions are, and
 * give the output errors that training starts from.
 *
 * <p>A <a href="https://www.deepnetts.com/cookbook/glossary/#loss-function">loss function</a> does two jobs:
 * <ol>
 *   <li>For each sample (or batch), {@link LossFunction#addPatternError}
 *       returns the <em>output errors</em>, {@code predicted - target}.
 *       The trainer passes them to the output layer, which turns them into
 *       deltas, and backpropagation starts from there.
 *   <li>It adds up a single number, the <em>loss</em>, which
 *       {@link LossFunction#getTotal()} returns. Training tries to make it
 *       small; it is what the trainer logs after each epoch.
 * </ol>
 *
 * <p>You don't create loss functions yourself. Pass a {@link LossType} to
 * a network builder, which picks the class:
 *
 * <table class="striped">
 *   <caption>Choosing a loss</caption>
 *   <thead>
 *     <tr><th scope="col">Task</th><th scope="col">Output layer</th>
 *         <th scope="col">{@code LossType}</th>
 *         <th scope="col">Class created</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row"><a href="https://www.deepnetts.com/cookbook/glossary/#regression">Regression</a></th>
 *         <td>{@code LINEAR}</td><td>{@code MEAN_SQUARED_ERROR}</td>
 *         <td>{@link MeanSquaredErrorLoss}</td></tr>
 *     <tr><th scope="row"><a href="https://www.deepnetts.com/cookbook/glossary/#binary-classification">Binary
 *         classification</a></th>
 *         <td>1 output, {@code SIGMOID}</td><td>{@code CROSS_ENTROPY}</td>
 *         <td>{@link BinaryCrossEntropyLoss}</td></tr>
 *     <tr><th scope="row"><a href="https://www.deepnetts.com/cookbook/glossary/#multiclass-classification">Multiclass
 *         classification</a></th>
 *         <td>1 output per class, {@code SOFTMAX}</td>
 *         <td>{@code CROSS_ENTROPY}</td>
 *         <td>{@link CrossEntropyLoss}</td></tr>
 *   </tbody>
 * </table>
 *
 * <p>Example:
 * <pre>{@code
 * FeedForwardNetwork net = FeedForwardNetwork.builder()
 *         .addInputLayer(4)
 *         .addFullyConnectedLayer(16)
 *         .addOutputLayer(3, ActivationType.SOFTMAX)
 *         .lossFunction(LossType.CROSS_ENTROPY)   // after addOutputLayer
 *         .build();
 * float loss = net.getLossFunction().valueFor(net, testSet);
 * }</pre>
 *
 * <p>Two things to know:
 * <ul>
 *   <li><b>Call {@code lossFunction} after {@code addOutputLayer}.</b> The
 *       builder chooses the class from the output layer's width, and fails
 *       with a {@code NullPointerException} if there is no output layer
 *       yet.
 *   <li><b>A loss object is stateful.</b> It keeps running sums between
 *       {@link LossFunction#reset()} calls, and returns the same error
 *       tensor every time, overwritten by the next call.
 * </ul>
 *
 * <h2>Further reading</h2>
 * <ul>
 *   <li><a href="https://www.deepnetts.com/cookbook/glossary/#mean-squared-error-mse">Glossary: mean squared
 *       error</a> and <a href="https://www.deepnetts.com/cookbook/glossary/#cross-entropy">cross-entropy</a>
 *   <li><a href="https://www.deepnetts.com/cookbook/lectures/04-model-development/#7-match-output-activation-and-loss">
 *       Lecture: match output activation and loss</a>
 * </ul>
 *
 * @since 4.0.0
 */
package deepnetts.net.loss;
