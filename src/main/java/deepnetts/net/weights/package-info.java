/**
 * Weight initialization: the random starting values of a network's
 * <a href="https://www.deepnetts.com/cookbook/glossary/#weight">weights</a>.
 *
 * <p>Training starts from random weights. If they are all the same, every
 * neuron of a layer learns the same thing; if they are too big or too
 * small, the signal grows or fades from layer to layer and training is
 * slow or fails. The layers choose a method themselves when the network
 * is built:
 * <table class="striped">
 * <caption>What the layers use</caption>
 * <thead><tr><th scope="col">Layer</th><th scope="col">Weights</th>
 * <th scope="col">Biases</th></tr></thead>
 * <tbody>
 * <tr><th scope="row">Fully connected, ReLU or leaky ReLU</th>
 * <td>{@link RandomWeights#he He}</td>
 * <td>all 0.1</td></tr>
 * <tr><th scope="row">Fully connected, other activations</th>
 * <td>{@link RandomWeights#xavier Xavier}</td>
 * <td>normal, mean 0.1, std 0.05</td></tr>
 * <tr><th scope="row">Convolutional</th>
 * <td>{@link RandomWeights#uniform(float[], int) uniform}</td>
 * <td>all 0.1 for ReLU, otherwise normal, mean 0.1, std 0.05</td></tr>
 * <tr><th scope="row">Output</th>
 * <td>{@link RandomWeights#xavier Xavier}</td>
 * <td>uniform in [-0.5, 0.5)</td></tr>
 * <tr><th scope="row">Softmax output</th>
 * <td>{@link RandomWeights#xavier Xavier}</td>
 * <td>all 0</td></tr>
 * </tbody>
 * </table>
 *
 * <p>All methods draw from one shared random generator, which also
 * shuffles data sets. It starts with the seed 123, so runs are repeatable
 * by default (with one thread); a network builder's {@code randomSeed(long)}
 * sets it to another value.
 *
 * @since 4.0.0
 */
package deepnetts.net.weights;
