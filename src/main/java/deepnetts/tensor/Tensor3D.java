package deepnetts.tensor;

import static deepnetts.tensor.Tensors.parseFloats;
import static deepnetts.tensor.Tensors.parseInts;
import deepnetts.util.DeepNettsException;
import deepnetts.util.Stats;
import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/**
 * A three-dimensional tensor with a depth, a number of rows and a number of
 * columns. It can be seen as a stack of {@code depth} matrices of the same
 * size, called channels.
 *
 * <p>Convolutional and pooling layers use a {@code Tensor3D} for images and
 * feature maps: an RGB image of 28 by 28 pixels is a tensor with depth 3,
 * 28 rows and 28 columns. Dimensions are always given in the order
 * {@code (depth, rows, cols)}.
 *
 * <p>The channels are stored one after another, and each channel is stored
 * column by column, like a {@link Tensor2D}: element {@code (ch, row, col)}
 * is at index {@code ch * rows * cols + col * rows + row} of
 * {@link #getValues()}.
 *
 * @see Tensors#random(int, int, int)
 * @see <a href="https://www.deepnetts.com/cookbook/lectures/06-convolutional-neural-networks/#images-as-tensors">Images as tensors (CNN lecture)</a>
 * @since 4.0.0
 */
public class Tensor3D extends TensorBase {

    /**
     * The number of rows, columns and channels.
     *
     * @serial
     */
    private final int rows, cols, depth; // depth or channels or batch - umesto depth bolje channels

    /**
     * Creates a tensor of the given size, with all elements set to zero.
     *
     * @param depth the number of channels
     * @param rows the number of rows in each channel
     * @param cols the number of columns in each channel
     * @throws IllegalArgumentException if any argument is less than 1
     */
    public Tensor3D(int depth, int rows, int cols) { // trebalo bi depth, rows, cols - fizicki depth bi trebalo da ide prvi da bi bilo brze - ovo bi dosta toga promenilo
        super(Shape.of(depth, rows, cols));
        if (rows <= 0) {
            throw new IllegalArgumentException("Number of rows cannot be negative or zero: " + rows);
        }
        if (cols <= 0) {
            throw new IllegalArgumentException("Number of columns cannot be negative or zero: " + cols);
        }
        if (depth <= 0) {
            throw new IllegalArgumentException("Depth cannot be negative or zero: " + depth);
        }

        this.rows = rows;
        this.cols = cols;
        this.depth = depth;

        this.values = new float[rows * cols * depth];
    }

    /**
     * Creates a tensor from a three-dimensional array, where
     * {@code vals[ch][r][c]} is the element in channel {@code ch}, row
     * {@code r} and column {@code c}. The values are copied.
     *
     * <p>The size is taken from {@code vals[0]} and {@code vals[0][0]}.
     * {@code vals} must not be empty, and all channels and rows must have that
     * size; otherwise the result is unspecified.
     *
     * @param vals the elements, as an array of channels, each an array of rows
     */
    public Tensor3D(final float[][][] vals) {
        super(Shape.of(vals.length, vals[0].length, vals[0][0].length));
        this.depth = vals.length; // ovo je channels first layout NCHW, zapravo chw
        this.rows = vals[0].length;
        this.cols = vals[0][0].length;

        this.values = new float[rows * cols * depth];

        // copy values from array
        for (int z = 0; z < depth; z++) {
            for (int row = 0; row < rows; row++) {
                for (int col = 0; col < cols; col++) {
                    set(vals[z][row][col], z, row, col);
                }
            }
        }
    }

    /**
     * Creates a tensor of the given size that uses the given array for its
     * values. The array is not copied, so later changes to it change this
     * tensor.
     *
     * <p>The values must be in storage order, as described in the
     * {@linkplain Tensor3D class description}: channel by channel, and column
     * by column within each channel.
     *
     * @param depth the number of channels
     * @param rows the number of rows in each channel
     * @param cols the number of columns in each channel
     * @param values the elements, in storage order
     * @throws IllegalArgumentException if any size is less than 1, or if
     *         {@code values.length} is not {@code depth * rows * cols}
     */
    public Tensor3D(int depth, int rows, int cols, float[] values) {
        super(Shape.of(depth, rows, cols));
        if (rows < 0) {
            throw new IllegalArgumentException("Number of rows cannot be negative: " + rows);
        }
        if (cols < 0) {
            throw new IllegalArgumentException("Number of cols cannot be negative: " + cols);
        }
        if (depth < 0) {
            throw new IllegalArgumentException("Depth cannot be negative: " + depth);
        }
        if (rows * cols * depth != values.length) {
            throw new IllegalArgumentException("Number of values does not match tensor dimensions! " + values.length);
        }

        this.rows = rows;
        this.cols = cols;
        this.depth = depth;

        this.values = values;

    }

    /**
     * Returns the element at the given channel, row and column. Each index
     * must be less than the size of its dimension; otherwise the result is
     * unspecified.
     *
     * @param ch the channel index, starting at 0
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     * @return the element at {@code (ch, row, col)}
     */
    public final float get(final int ch, final int row, final int col) {
        final int idx = ch * rows * cols + col * rows + row;  // col major      
        // final int idx = ch * rows * cols + row * cols + col;  // row major      
        return values[idx];
    }

    /**
     * Sets the element at the given channel, row and column. Note that the
     * value comes first. Each index must be less than the size of its
     * dimension; otherwise the result is unspecified.
     *
     * @param val the new value
     * @param ch the channel index, starting at 0
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void set(final float val, final int ch, final int row, final int col) {
        final int idx = ch * rows * cols + col * rows + row; // col major
        // final int idx = ch * rows * cols + row * cols + col;  // row major      
        values[idx] = val;
    }

    /**
     * Adds the given value to the element at the given channel, row and column.
     *
     * @param value the value to add
     * @param z the channel index, starting at 0
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void add(final float value, final int z, final int row, final int col) {
        final int idx = z * rows * cols + col * rows + row;
        // final int idx = z * rows * cols + row * cols + col;  // row major      
        values[idx] += value;
    }

    /**
     * Subtracts the given value from the element at the given channel, row and
     * column.
     *
     * @param val the value to subtract
     * @param z the channel index, starting at 0
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void sub(final float val, final int z, final int row, final int col) {
        final int idx = z * rows * cols + col * rows + row;
        // final int idx = z * rows * cols + row * cols + col;  // row major      
        values[idx] -= val;
    }

    /**
     * Returns a deep copy of this tensor.
     *
     * <p>Use this method rather than {@link #clone()}, which this class does
     * not override and which returns a plain {@link TensorBase}.
     *
     * @return a new {@code Tensor3D} with the same size and values
     */
    @Override
    public TensorBase copy() {
        Tensor3D newTensor = new Tensor3D(depth, rows, cols);
        System.arraycopy(this.values, 0, newTensor.values, 0, this.values.length);
        return newTensor;
    }

    /**
     * Returns the number of columns in each channel.
     *
     * @return the number of columns
     */
    public final int cols() {
        return cols;
    }

    /**
     * Returns the number of rows in each channel.
     *
     * @return the number of rows
     */
    public final int rows() {
        return rows;
    }

    // napravi alias get channels, mozda tako nazovi i dimenzije tenzora
    /**
     * Returns the number of channels.
     *
     * @return the depth of this tensor
     */
    public final int depth() {
        return depth;
    }

    // izgleda da se nigde ne koristi
    /**
     * Copies all values of one channel into the given array, in storage order
     * (column by column).
     *
     * @param ch the index of the channel, starting at 0
     * @param buff the array to copy into; must have at least
     *        {@code rows() * cols()} elements
     * @throws IndexOutOfBoundsException if {@code ch} is out of range or
     *         {@code buff} is too short
     */
    public final void copy2DSubChannel(final int ch, final float[] buff) {
        final int channelSize = rows * cols; // za 3D tenzor velicina kanala je rows * cols
        System.arraycopy(values, ch * channelSize, buff, 0, channelSize);
    }

    /**
     * Sets all elements of one row in one channel. Note that the values come
     * first.
     *
     * @param rowData the new values of the row, one per column
     * @param depthIdx the index of the channel, starting at 0
     * @param rowIdx the index of the row, starting at 0
     * @throws RuntimeException if {@code rowData.length} is not
     *         {@link #cols()}, or if an index is too large
     */
    public void setRow(float[] rowData, int depthIdx, int rowIdx) {
        if (rowData.length != cols) {
            throw new RuntimeException("Row length does not match the number of tensor columns:" + rowData.length);
        }
        if (rowIdx >= rows) {
            throw new RuntimeException("Row index is greater then the  number of tensor rows:" + rowIdx);
        }
        if (depthIdx >= depth) {
            throw new RuntimeException("Depth index is greater then the  number of tensor depth:" + depthIdx);
        }

        for (int col = 0; col < rowData.length; col++) {
            set(rowData[col], depthIdx, rowIdx, col);
        }
    }

    // moze da se izbegne get nego samo od do u nizu values
    /**
     * Returns the mean (average) of all values in one channel.
     *
     * @apiNote Used for example to center images channel by channel.
     *
     * @param ch the index of the channel, starting at 0
     * @return the mean of the channel's values
     */
    public float channelMean(int ch) {
        float sum = 0;
        for (int c = 0; c < cols; c++) {
            for (int r = 0; r < rows; r++) {
                sum += get(ch, r, c);
            }
        }

        return sum / (rows * cols);
    }

    /**
     * Divides every value in one channel by the given value.
     *
     * @param val the divisor
     * @param ch the index of the channel, starting at 0
     */
    public void divChannel(float val, int ch) {
        for (int c = 0; c < cols; c++) {
            for (int r = 0; r < rows; r++) {
                final float newVal = get(ch, r, c) / val;
                set(newVal, ch, r, c);
            }
        }
    }

    /**
     * Reads a tensor from a text file written by {@link #toFile(String)}.
     * The file has a three-line header, then one row per line, channel after
     * channel:
     *
     * <pre>
     * dims:3
     * shape:2,2,3
     * values:
     * 1.0, 2.0, 3.0
     * ...
     * </pre>
     *
     * @param filePath the path of the file to read
     * @return a new tensor with the values from the file
     * @throws DeepNettsException if the file does not describe a 3D tensor
     * @throws IOException if the file cannot be read
     * @throws NumberFormatException if a value is not a valid number
     * @see Tensors#fromFile(String)
     */
    public static Tensor3D fromFile(String filePath) throws IOException {
        Path path = Paths.get(filePath);
        List<String> lines = Files.readAllLines(path);

        String dimLine = lines.get(0);
        String dimStr = dimLine.substring(dimLine.lastIndexOf(":") + 1);
        int dim = Integer.parseInt(dimStr);
        String shapeStr = lines.get(1);
        shapeStr = shapeStr.substring(shapeStr.lastIndexOf(":") + 1);
        int[] shape = parseInts(shapeStr);

        if (dim == 3) {
            int depth = shape[0];
            int rows = shape[1];
            int cols = shape[2];
            Tensor3D tensor = new Tensor3D(depth, rows, cols);
            int rowIdx = 0, depthIdx = 0;
            for (int i = 3; i < lines.size(); i++) {
                float[] rowVals = parseFloats(lines.get(i));
                tensor.setRow(rowVals, depthIdx, rowIdx);
                rowIdx++;
                if (rowIdx == rows) {
                    rowIdx = 0;
                    depthIdx++;
                }
            }
            return tensor;
        }

        throw new DeepNettsException("Error reading 3d tensor from file: " + filePath);

    }

    /**
     * Returns the shape and all values of this tensor as a string, one row per
     * line and one channel after another. The format is meant for logging and
     * may change.
     *
     * @return a string representation of this tensor
     */
    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();

        sb.append(this.shape.toString());
        sb.append(" values:");
        sb.append("\n");
        for (int d = 0; d < depth; d++) {
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    sb.append(get(d, r, c));
                    if (c < cols - 1) {
                        sb.append(",");
                    }
                }
                sb.append("\n");
            }
            sb.append("\n");
        }
        sb.append("]");

        return sb.toString();
    }

    /**
     * Writes this tensor to a text file, in the format read by
     * {@link #fromFile(String)}. An existing file is overwritten.
     *
     * @param filePath the path of the file to write
     * @throws IOException if the file cannot be written
     */
    public void toFile(String filePath) throws IOException {
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(filePath))) {
            writer.write("dims:3\n");
            writer.write(String.format("shape:%d,%d,%d\n",
                    this.depth(), this.rows(), this.cols()));
            writer.write("values:\n");

            for (int z = 0; z < this.depth(); z++) {
                for (int row = 0; row < this.rows(); row++) {
                    for (int col = 0; col < this.cols(); col++) {
                        float val = this.get(z, row, col);
                        writer.write(Float.toString(val));
                        if (col < this.cols() - 1) {
                            writer.write(", ");
                        }
                    }
                    writer.write("\n");
                }
            }
        }
    }

}
