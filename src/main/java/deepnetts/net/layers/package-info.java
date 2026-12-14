/**
 * Provides the layers that make up a neural network. Each layer takes the
 * outputs of the layer before it, computes its own outputs, and in training
 * passes its errors back to the layer before it.
 *
 * <p>You rarely create layers directly. Network builders create them,
 * connect them in order and initialize them:
 *
 * <pre>{@code
 * ConvolutionalNetwork net = ConvolutionalNetwork.builder()
 *         .addInputLayer(28, 28, 1)                  // InputLayer
 *         .addConvolutionalLayer(8, 3)               // ConvolutionalLayer
 *         .addMaxPoolingLayer(2, 2)                  // MaxPoolingLayer
 *         .addFullyConnectedLayer(16)                // FlattenLayer is added
 *         .addOutputLayer(10, ActivationType.SOFTMAX) // SoftmaxOutputLayer
 *         .build();
 * }</pre>
 *
 * <table class="striped">
 *   <caption>Layers used by the network builders</caption>
 *   <thead>
 *     <tr><th scope="col">Layer</th><th scope="col">What it does</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">{@link deepnetts.net.layers.InputLayer}</th>
 *         <td>holds the input; always first</td></tr>
 *     <tr><th scope="row">{@link deepnetts.net.layers.ConvolutionalLayer}</th>
 *         <td>slides filters over an image to detect patterns</td></tr>
 *     <tr><th scope="row">{@link deepnetts.net.layers.MaxPoolingLayer}</th>
 *         <td>shrinks feature maps, keeping the largest values</td></tr>
 *     <tr><th scope="row">{@link deepnetts.net.layers.FlattenLayer}</th>
 *         <td>turns feature maps into a vector; added automatically</td></tr>
 *     <tr><th scope="row">{@link deepnetts.net.layers.FullyConnectedLayer}</th>
 *         <td>connects every input to every neuron</td></tr>
 *     <tr><th scope="row">{@link deepnetts.net.layers.OutputLayer},
 *         {@link deepnetts.net.layers.SoftmaxOutputLayer}</th>
 *         <td>produces the prediction; always last</td></tr>
 *     <tr><th scope="row">{@link deepnetts.net.layers.CBOWEmbeddingLayer},
 *         {@link deepnetts.net.layers.SkipGramEmbeddingLayer}</th>
 *         <td>look up word vectors, in word2vec networks</td></tr>
 *   </tbody>
 * </table>
 *
 * <p>{@link deepnetts.net.layers.EmbeddingLayer},
 * {@link deepnetts.net.layers.FlatEmbeddingLayer},
 * {@link deepnetts.net.layers.LayerNorm} and
 * {@link deepnetts.net.layers.ResidualLayer} are experimental: no network
 * builder uses them yet.
 *
 * <h2>How a layer works</h2>
 *
 * <ol>
 *   <li>{@link deepnetts.net.layers.AbstractLayer#init() init()} creates the
 *       output, error and weight tensors, sized from the previous layer.
 *   <li>{@link deepnetts.net.layers.Layer#forward() forward()} computes the
 *       outputs from the previous layer's outputs.
 *   <li>In training, {@link deepnetts.net.layers.Layer#backward() backward()}
 *       computes this layer's errors (deltas) from the next layer's, and the
 *       weight changes, and
 *       {@link deepnetts.net.layers.AbstractLayer#applyWeightChanges()
 *       applyWeightChanges()} adds the changes to the weights.
 * </ol>
 *
 * <p>Layers share tensors instead of copying them: a layer's inputs
 * <em>are</em> the previous layer's outputs.
 *
 * <h2>Further reading</h2>
 *
 * <ul>
 *   <li><a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#check-the-dimensions">Check
 *       the dimensions</a> (developer guide)
 *   <li><a href="https://www.deepnetts.com/cookbook/glossary/#hidden-layer">Hidden
 *       layer</a>,
 *       <a href="https://www.deepnetts.com/cookbook/glossary/#forward-propagation">forward
 *       propagation</a> and
 *       <a href="https://www.deepnetts.com/cookbook/glossary/#backpropagation">backpropagation</a>
 *       (glossary)
 * </ul>
 *
 * @see deepnetts.net.layers.activation
 * @since 4.0.0
 */
package deepnetts.net.layers;
