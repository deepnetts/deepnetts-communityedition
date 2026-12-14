/**
 * Provides the activation functions that a layer applies to its weighted
 * sums to produce its outputs, together with their derivatives, which are
 * used in training.
 *
 * <p>Choose a function by its
 * {@link ActivationType} when you add a
 * layer:
 *
 * <pre>{@code
 * FeedForwardNetwork net = FeedForwardNetwork.builder()
 *         .addInputLayer(4)
 *         .addFullyConnectedLayer(8, ActivationType.TANH)
 *         .addOutputLayer(1, ActivationType.SIGMOID)
 *         .build();
 * }</pre>
 *
 * <table class="striped">
 *   <caption>Activation types</caption>
 *   <thead>
 *     <tr><th scope="col">Type</th><th scope="col">Output range</th>
 *         <th scope="col">Typical use</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">{@code RELU}</th><td>0 and above</td>
 *         <td>hidden layers; the default</td></tr>
 *     <tr><th scope="row">{@code LEAKY_RELU}</th><td>any value</td>
 *         <td>hidden layers, when many ReLU outputs get stuck at 0</td></tr>
 *     <tr><th scope="row">{@code TANH}</th><td>-1 to 1</td>
 *         <td>hidden layers</td></tr>
 *     <tr><th scope="row">{@code SIGMOID}</th><td>0 to 1</td>
 *         <td>output layer for binary classification</td></tr>
 *     <tr><th scope="row">{@code SOFTMAX}</th><td>0 to 1, summing to 1</td>
 *         <td>output layer for multiclass classification</td></tr>
 *     <tr><th scope="row">{@code LINEAR}</th><td>any value</td>
 *         <td>output layer for regression</td></tr>
 *   </tbody>
 * </table>
 *
 * <h2>Two things to know</h2>
 *
 * <ul>
 *   <li><b>Functions change the tensor they are applied to.</b> The
 *       {@code apply} methods overwrite each value {@code x} with
 *       {@code f(x)}.
 *   <li><b>{@code getPrime} takes the output, not the input.</b>
 *       {@link ActivationFunction#getPrime(float)}
 *       expects {@code y = f(x)}, because the derivative is cheaper to
 *       compute from the output, which the layer has already stored. The
 *       exception is {@link SoftSign}.
 * </ul>
 *
 * <h2>Further reading</h2>
 *
 * <ul>
 *   <li><a href="https://www.deepnetts.com/cookbook/lectures/02-neural-networks/#activation-functions">Activation
 *       functions</a> (neural networks lecture)
 *   <li><a href="https://www.deepnetts.com/cookbook/lectures/04-model-development/#7-match-output-activation-and-loss">Match
 *       output, activation, and loss</a> (model development lecture)
 *   <li><a href="https://www.deepnetts.com/cookbook/glossary/#activation-function">Activation
 *       function</a> and
 *       <a href="https://www.deepnetts.com/cookbook/glossary/#vanishing-gradient">vanishing
 *       gradient</a> (glossary)
 *   <li>Complete models for
 *       <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#regression">regression</a>,
 *       <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#binary-classification">binary
 *       classification</a> and
 *       <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#multiclass-classification">multiclass
 *       classification</a> (developer guide)
 * </ul>
 *
 * @see deepnetts.net.layers
 * @since 4.0.0
 */
package deepnetts.net.layers.activation;
