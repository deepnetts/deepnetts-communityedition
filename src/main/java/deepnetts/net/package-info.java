/**
 * Neural networks: the classes that put layers, a loss function and a
 * trainer together into one model you can train, use and save.
 *
 * <p>A <a href="https://www.deepnetts.com/cookbook/glossary/#neural-network">neural network</a> here is a list of
 * layers. The first is an {@link deepnetts.net.layers.InputLayer}, the last
 * is an {@link deepnetts.net.layers.OutputLayer}, and the layers between
 * them are hidden layers. You never call a constructor: each network class
 * has a builder that adds the layers in order, connects them and creates
 * their weights.
 *
 * <table class="striped">
 *   <caption>Network classes</caption>
 *   <thead>
 *     <tr><th scope="col">Class</th><th scope="col">Use it for</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">{@link FeedForwardNetwork}</th>
 *         <td>tables of numbers: regression and classification</td></tr>
 *     <tr><th scope="row">{@link ConvolutionalNetwork}</th>
 *         <td>images</td></tr>
 *     <tr><th scope="row">{@link CBOWNetwork}, {@link SkipGramNetwork}</th>
 *         <td>experimental: learning word embeddings</td></tr>
 *   </tbody>
 * </table>
 *
 * <p>A network for three classes with four inputs:
 * <pre>{@code
 * FeedForwardNetwork net = FeedForwardNetwork.builder()
 *         .addInputLayer(4)
 *         .addFullyConnectedLayer(8, ActivationType.RELU)
 *         .addOutputLayer(3, ActivationType.SOFTMAX)
 *         .lossFunction(LossType.CROSS_ENTROPY) // after addOutputLayer
 *         .randomSeed(123)
 *         .build();
 * net.getTrainer().setStopEpochs(100);
 * net.train(trainingSet);
 * float[] probabilities = net.predict(5.1f, 3.5f, 1.4f, 0.2f);
 * net.save("iris.dnet");
 * }</pre>
 *
 * <p>Three things to know:
 * <ul>
 *   <li><b>The builder does not check the network.</b> Without an output
 *       layer or a loss function, {@code build()} succeeds and the network
 *       fails later with a {@code NullPointerException}. Always add an
 *       input layer first, an output layer last, and then a loss function.
 *   <li><b>Results are shared, not copied.</b> {@code predict} returns the
 *       output layer's own tensor (or its array), and the next prediction
 *       overwrites it. Copy a result you want to keep.
 *   <li><b>A network chooses its number of threads when it is created or
 *       loaded.</b> A small network uses 1 thread and a large one several. To
 *       choose the number yourself, call
 *       {@link deepnetts.core.DeepNetts#setMaxThreads(int)} first. A
 *       convolutional network in batch mode works only with 1, so set it if
 *       the network is large.
 * </ul>
 *
 * @see <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/">Developer guide: creating a model</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#model">Glossary: model</a>
 * @since 4.0.0
 */
package deepnetts.net;
