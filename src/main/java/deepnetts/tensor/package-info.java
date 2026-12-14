/**
 * Provides the multidimensional arrays (tensors) that hold every number a
 * Deep Netts network works with: inputs, outputs, weights, biases, errors
 * and gradients.
 *
 * <h2>Choosing a class</h2>
 *
 * <p>Use the class that matches the number of dimensions you need. All of
 * them extend {@link deepnetts.tensor.TensorBase}, which provides the
 * arithmetic, and implement {@link deepnetts.tensor.Tensor}. Static
 * factories are in {@link deepnetts.tensor.Tensors}.
 *
 * <table class="striped">
 *   <caption>Tensor classes and their typical use</caption>
 *   <thead>
 *     <tr><th scope="col">Class</th><th scope="col">Shape</th>
 *         <th scope="col">Typical use</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">{@link deepnetts.tensor.Tensor1D}</th>
 *         <td>{@code (size)}</td>
 *         <td>outputs and biases of a fully connected layer</td></tr>
 *     <tr><th scope="row">{@link deepnetts.tensor.Tensor2D}</th>
 *         <td>{@code (rows, cols)}</td>
 *         <td>weights of a fully connected layer; a batch of outputs, one
 *             column per sample</td></tr>
 *     <tr><th scope="row">{@link deepnetts.tensor.Tensor3D}</th>
 *         <td>{@code (depth, rows, cols)}</td>
 *         <td>an image or feature map, one channel per depth index</td></tr>
 *     <tr><th scope="row">{@link deepnetts.tensor.Tensor4D}</th>
 *         <td>{@code (fourthDim, depth, rows, cols)}</td>
 *         <td>convolutional filters; a batch of feature maps</td></tr>
 *   </tbody>
 * </table>
 *
 * <h2>Example</h2>
 *
 * <pre>{@code
 * // A 2 x 3 matrix, given row by row
 * Tensor2D m = new Tensor2D(new float[][] {{1, 2, 3},
 *                                          {4, 5, 6}});
 * float x = m.get(1, 2);          // 6.0: row 1, column 2
 * m.multiply(2).add(1);           // changes m: every element is now 2x + 1
 *
 * // An RGB image of 28 x 28 pixels: 3 channels of 28 rows and 28 columns
 * Tensor3D image = new Tensor3D(3, 28, 28);
 * image.set(0.5f, 0, 10, 10);     // channel 0, row 10, column 10
 * }</pre>
 *
 * <h2>Three things to know</h2>
 *
 * <ul>
 *   <li><b>Operations change the tensor they are called on.</b>
 *       {@code a.add(b)} stores the sum in {@code a}. Use
 *       {@link deepnetts.tensor.TensorBase#copy()} to keep the original.
 *   <li><b>Values are stored column by column.</b> Every tensor keeps its
 *       values in one {@code float[]}, returned without copying by
 *       {@link deepnetts.tensor.Tensor#getValues()}. Element
 *       {@code (row, col)} of a {@code Tensor2D} is at index
 *       {@code col * rows + row}, so the matrix above is stored as
 *       {@code [1, 4, 2, 5, 3, 6]}. Channels and higher dimensions follow
 *       one after another.
 *   <li><b>Tensors are not thread-safe, and layers reuse them.</b> A tensor
 *       returned by a layer may be overwritten by the next forward or
 *       backward pass.
 * </ul>
 *
 * <h2>Further reading</h2>
 *
 * <ul>
 *   <li><a href="https://www.deepnetts.com/cookbook/lectures/06-convolutional-neural-networks/#images-as-tensors">Images
 *       as tensors</a> and
 *       <a href="https://www.deepnetts.com/cookbook/lectures/06-convolutional-neural-networks/#convolution-and-feature-maps">convolution
 *       and feature maps</a> (convolutional networks lecture)
 *   <li><a href="https://www.deepnetts.com/cookbook/glossary/#batch">Batch</a>,
 *       <a href="https://www.deepnetts.com/cookbook/glossary/#mini-batch">mini-batch</a>,
 *       <a href="https://www.deepnetts.com/cookbook/glossary/#weight">weight</a>
 *       and <a href="https://www.deepnetts.com/cookbook/glossary/#bias">bias</a>
 *       (glossary)
 *   <li><a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#check-the-dimensions">Check
 *       the dimensions</a> (developer guide)
 * </ul>
 *
 * @see deepnetts.net.layers
 * @since 4.0.0
 */
package deepnetts.tensor;
