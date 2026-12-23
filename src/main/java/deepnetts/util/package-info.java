/**
 * Helpers used by the rest of the library: saving and loading networks,
 * multithreading, random numbers, logging, statistics and image files.
 *
 * <p>Most programs need only {@link FileIO} (through
 * {@link deepnetts.net.NeuralNetwork#save} and
 * {@link FileIO#createFromFile(String, Class)}) and
 * {@link DeepNettsException}. The rest are building blocks for the
 * library itself or small tools.
 * <table class="striped">
 * <caption>Classes by task</caption>
 * <thead><tr><th scope="col">Task</th><th scope="col">Classes</th></tr></thead>
 * <tbody>
 * <tr><th scope="row">Save and load networks</th>
 * <td>{@link FileIO}, {@link TensorflowUtils}</td></tr>
 * <tr><th scope="row">Errors</th>
 * <td>{@link DeepNettsException}</td></tr>
 * <tr><th scope="row">Statistics</th>
 * <td>{@link Statistics}, {@link Stats}, {@link Range}</td></tr>
 * <tr><th scope="row">Threads</th>
 * <td>{@link DeepNettsThreadPool}, {@link CallableRangeConsumer},
 * {@link CallableIntConsumer}, {@link RangeConsumer},
 * {@link PhysicalCores}</td></tr>
 * <tr><th scope="row">Random numbers</th>
 * <td>{@link RandomGenerator}</td></tr>
 * <tr><th scope="row">Logging</th>
 * <td>{@link DeepNettsLogManager}, {@link Debugger}</td></tr>
 * <tr><th scope="row">Settings</th>
 * <td>{@link TypedProperties}, {@link Parameter}, {@link Parameters},
 * {@link DeepNettsRunner}</td></tr>
 * <tr><th scope="row">CSV files</th>
 * <td>{@link CsvFormat}, {@link ColumnType}</td></tr>
 * <tr><th scope="row">JSON</th>
 * <td>{@link Json}</td></tr>
 * <tr><th scope="row">Results</th>
 * <td>{@link LabelProbabilities}</td></tr>
 * <tr><th scope="row">Images</th>
 * <td>{@link ImageUtils}, {@link ImageSetUtils}, {@link BoundingBox} and
 * small image tools</td></tr>
 * </tbody>
 * </table>
 *
 * <p>Example: save a trained network and load it again.
 * <pre>{@code
 * network.save("iris.dnet");
 * FeedForwardNetwork loaded =
 *         FileIO.createFromFile("iris.dnet", FeedForwardNetwork.class);
 * }</pre>
 *
 * <p>Three things to know:
 * <ul>
 * <li>{@link FileIO#toJson} saves only the architecture, not the
 * weights.</li>
 * <li>Exceptions thrown inside {@link DeepNettsThreadPool} tasks are lost
 *.</li>
 * <li>{@link Statistics#missingValuesCount(float[])} always returns 0
 *.</li>
 * </ul>
 *
 * @since 4.0.0
 */
package deepnetts.util;
