/**
 * Scalers: classes that change the values of a data set to similar
 * ranges, so that no feature outweighs the others only because its
 * numbers are bigger.
 *
 * <table class="striped">
 * <caption>Scalers</caption>
 * <thead><tr><th scope="col">Class</th><th scope="col">Each value becomes</th>
 * <th scope="col">Scales</th></tr></thead>
 * <tbody>
 * <tr><th scope="row">{@link Standardizer}</th>
 * <td>(x - mean) / standard deviation</td>
 * <td>inputs</td></tr>
 * <tr><th scope="row">{@link MaxScaler}</th>
 * <td>x / largest absolute value</td>
 * <td>inputs and targets</td></tr>
 * <tr><th scope="row">{@link MinMaxScaler}</th>
 * <td>(x - min) / (max - min)</td>
 * <td>inputs and targets</td></tr>
 * <tr><th scope="row">{@link RangeScaler}</th>
 * <td>(x - min) / (max - min), with min and max you give</td>
 * <td>inputs and targets</td></tr>
 * <tr><th scope="row">{@link DecimalScaler}</th>
 * <td>x / a power of 10</td>
 * <td>inputs and targets</td></tr>
 * </tbody>
 * </table>
 *
 * <pre>{@code
 * Standardizer scaler = new Standardizer(trainingSet); // learn mean and std
 * scaler.apply(trainingSet);                           // scale in place
 * scaler.apply(testSet);
 * scaler.scaleInput(newInput);                         // before predict
 * }</pre>
 *
 * <p>Three things to know:
 * <ul>
 *   <li><b>Create the scaler from the training set only</b>, then apply
 *       it to the test set and to every new input. Computing it from all
 *       the data lets the test set leak into training.
 *   <li><b>Scaling is in place.</b> The data set's tensors are changed;
 *       apply a scaler only once.
 *   <li><b>Most scalers also scale the targets.</b> Then the network
 *       predicts scaled values: undo the scaling with
 *       {@link MaxScaler#deNormalizeOutputs(TensorBase)}. Only
 *       {@code MaxScaler} can undo it.
 * </ul>
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#standardization">Glossary: standardization</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#min-max-scaling">Glossary: min-max scaling</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#data-leakage">Glossary: data leakage</a>
 * @since 4.0.0
 */
package deepnetts.data.norm;