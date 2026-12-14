/**
 * Data sets: the examples a network learns from, and the tools to load,
 * split and prepare them.
 *
 * <p>A data set is a list of items. Each item ({@link MLDataItem}) is one
 * <a href="https://www.deepnetts.com/cookbook/glossary/#sample">sample</a>: an input tensor (the
 * <a href="https://www.deepnetts.com/cookbook/glossary/#feature">features</a>) and the
 * <a href="https://www.deepnetts.com/cookbook/glossary/#target">target</a> output the network should learn to
 * give for it.
 * <table class="striped">
 * <caption>Classes in this package</caption>
 * <thead><tr><th scope="col">Class</th><th scope="col">Use it
 * for</th></tr></thead>
 * <tbody>
 * <tr><th scope="row">{@link TabularDataSet}</th>
 * <td>rows of numbers, for example loaded from a CSV file</td></tr>
 * <tr><th scope="row">{@link ImageSet}</th>
 * <td>labeled images, for convolutional networks</td></tr>
 * <tr><th scope="row">{@link DataSetItem}, {@link ExampleImage}</th>
 * <td>one row, one image</td></tr>
 * <tr><th scope="row">{@link DataSets}</th>
 * <td>reading CSV files, splitting, scaling, one-hot encoding</td></tr>
 * <tr><th scope="row">{@link TrainTestSplit}</th>
 * <td>the two parts of a <a href="https://www.deepnetts.com/cookbook/glossary/#traintest-split">train/test
 * split</a></td></tr>
 * </tbody>
 * </table>
 *
 * <p>The usual steps: read the data, split it, scale it (see
 * {@link deepnetts.data.norm}), train, and scale every new input the
 * same way before you predict.
 * <pre>{@code
 * // iris.csv: a header row, 4 input columns, then 3 one-hot target columns
 * TabularDataSet data = DataSets.readCsv("iris.csv", 4, 3, true);
 * TrainTestSplit split = data.trainTestSplit(0.7);
 *
 * Standardizer scaler = new Standardizer(split.getTrainingSet());
 * scaler.apply(split.getTrainingSet());   // fit on the training set only,
 * scaler.apply(split.getTestSet());       // then apply to both
 *
 * net.train(split.getTrainingSet());
 *
 * Tensor1D input = new Tensor1D(new float[] {5.1f, 3.5f, 1.4f, 0.2f});
 * scaler.scaleInput(input);               // scale new inputs too
 * float[] probabilities = net.predict(input.getValues());
 * }</pre>
 *
 * <p>Three things to know:
 * <ul>
 *   <li><b>Everything works in place and shares objects.</b> Scalers
 *       change the item tensors themselves. Splitting shuffles the
 *       original data set, and the parts hold the same item objects, not
 *       copies.
 *   <li><b>Splitting rounds each part down.</b> A part gets
 *       {@code (int) (size * fraction)} items, so a few items can be left
 *       out of every part.
 *   <li><b>Empty cells and {@code NA} become {@code NaN} in input
 *       columns.</b> In target columns they are not handled correctly;
 *       see {@link DataSets#readCsv(File, int, int, boolean, String)}.
 * </ul>
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#dataset">Glossary: dataset</a>
 * @since 4.0.0
 */
package deepnetts.data;
