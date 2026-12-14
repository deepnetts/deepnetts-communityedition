package deepnetts.tensor;

import static deepnetts.tensor.Tensors.parseFloats;
import static deepnetts.tensor.Tensors.parseInts;
import deepnetts.util.DeepNettsException;
import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/**
 * A four-dimensional tensor: a list of {@link Tensor3D}-like blocks of the
 * same size. Dimensions are always given in the order
 * {@code (fourthDim, depth, rows, cols)}.
 *
 * <p>Deep Netts uses a {@code Tensor4D} for two things:
 * <ul>
 *   <li>the filters of a convolutional layer, with one 3D filter per index of
 *       the fourth dimension: {@code (filters, inputChannels, rows, cols)};
 *   <li>a batch of feature maps, with one 3D map per sample:
 *       {@code (samples, channels, rows, cols)}.
 * </ul>
 *
 * <p>The blocks are stored one after another, each block channel by channel,
 * and each channel column by column: element {@code (f, ch, row, col)} is at
 * index {@code f * depth * rows * cols + ch * rows * cols + col * rows + row}
 * of {@link #getValues()}.
 *
 * @see Tensors#random(int, int, int, int)
 * @see <a href="https://www.deepnetts.com/cookbook/lectures/06-convolutional-neural-networks/#convolution-and-feature-maps">Convolution and feature maps (CNN lecture)</a>
 * @since 4.0.0
 */
public class Tensor4D extends TensorBase {

    // depth == channels, fourth= batch dim4
    /**
     * The size of each dimension.
     *
     * @serial
     */
    private final int rows, cols, depth, fourthDim;

    /**
     * Creates a tensor of the given size, with all elements set to zero.
     *
     * @param fourthDim the size of the fourth (outermost) dimension, such as
     *        the number of filters or samples
     * @param depth the number of channels in each block
     * @param rows the number of rows in each channel
     * @param cols the number of columns in each channel
     * @throws IllegalArgumentException if any argument is less than 1
     */
    public Tensor4D(int fourthDim, int depth, int rows, int cols) {
        super(Shape.of(fourthDim, depth, rows, cols));

        if (rows < 0) {
            throw new IllegalArgumentException("Number of rows cannot be negative: " + rows);
        }
        if (cols < 0) {
            throw new IllegalArgumentException("Number of cols cannot be negative: " + cols);
        }
        if (depth < 0) {
            throw new IllegalArgumentException("Depth cannot be negative: " + depth);
        }
        if (fourthDim < 0) {
            throw new IllegalArgumentException("fourthDim cannot be negative: " + fourthDim);
        }

        this.rows = rows;
        this.cols = cols;
        this.depth = depth;
        this.fourthDim = fourthDim;

        this.values = new float[rows * cols * depth * fourthDim];
    }

    /**
     * Creates a tensor of the given size that uses the given array for its
     * values. The array is not copied, so later changes to it change this
     * tensor.
     *
     * <p>The values must be in storage order, as described in the
     * {@linkplain Tensor4D class description}. {@code values.length} must be
     * {@code fourthDim * depth * rows * cols}; otherwise the result is
     * unspecified.
     *
     * @param fourthDim the size of the fourth (outermost) dimension
     * @param depth the number of channels in each block
     * @param rows the number of rows in each channel
     * @param cols the number of columns in each channel
     * @param values the elements, in storage order
     * @throws IllegalArgumentException if any size is less than 1
     */
    public Tensor4D(int fourthDim, int depth, int rows, int cols, float[] values) {
        super(Shape.of(fourthDim, depth, rows, cols));

        if (rows < 0) {
            throw new IllegalArgumentException("Number of rows cannot be negative: " + rows);
        }
        if (cols < 0) {
            throw new IllegalArgumentException("Number of cols cannot be negative: " + cols);
        }
        if (depth < 0) {
            throw new IllegalArgumentException("Depth cannot be negative: " + depth);
        }
        if (fourthDim < 0) {
            throw new IllegalArgumentException("fourthDim cannot be negative: " + fourthDim);
        }

        this.rows = rows;
        this.cols = cols;
        this.depth = depth;
        this.fourthDim = fourthDim;

        this.values = values;
    }

    /**
     * Creates a tensor from a four-dimensional array, where
     * {@code vals[f][ch][r][c]} is the element at those indexes. The values are
     * copied.
     *
     * <p>The size is taken from the first element at each level. No part may
     * be empty, and all parts must have that size; otherwise the result is
     * unspecified.
     *
     * @param vals the elements
     */
    public Tensor4D(final float[][][][] vals) {
        super(Shape.of(vals.length, vals[0].length, vals[0][0].length, vals[0][0][0].length));

        this.fourthDim = vals.length;
        this.depth = vals[0].length;
        this.rows = vals[0][0].length;
        this.cols = vals[0][0][0].length;

        this.values = new float[rows * cols * depth * fourthDim];

        // copyFrom array
        for (int f = 0; f < fourthDim; f++) {
            for (int z = 0; z < depth; z++) {
                for (int row = 0; row < rows; row++) {
                    for (int col = 0; col < cols; col++) {
                        set(vals[f][z][row][col], f, z, row, col);
                    }
                }
            }
        }
    }

    /**
     * Returns the element at the given position. Each index must be less than
     * the size of its dimension; otherwise the result is unspecified.
     *
     * @param ch the index in the fourth dimension, such as the filter
     * @param inCh the channel index within that block
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     * @return the element at {@code (ch, inCh, row, col)}
     */
    public final float get(final int ch, final int inCh, final int row, final int col) {
        final int idx = ch * rows * cols * depth + inCh * rows * cols + col * rows + row;
        // final int idx = ch * rows * cols * depth + inCh * rows * cols + row * cols + col;
        return values[idx];
    }

    /**
     * Sets the element at the given position. Note that the value comes first.
     * Each index must be less than the size of its dimension; otherwise the
     * result is unspecified.
     *
     * @param val the new value
     * @param ch the index in the fourth dimension, such as the filter
     * @param inCh the channel index within that block
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void set(final float val, final int ch, final int inCh, final int row, final int col) {
        final int idx = ch * rows * cols * depth + inCh * rows * cols + col * rows + row; // jajbrze vrti low, samo je logicki raspored dakav
//        final int idx = ch * rows * cols * depth + inCh * rows * cols + row * cols + col;
        values[idx] = val;
    }

    /**
     * Adds the given value to the element at the given position.
     *
     * @param value the value to add
     * @param fourth the index in the fourth dimension
     * @param z the channel index within that block
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void add(final float value, final int fourth, final int z, final int row, final int col) {
        final int idx = fourth * rows * cols * depth + z * rows * cols + col * rows + row;
        // final int idx = fourth * rows * cols * depth + z * rows * cols + row * cols + col;
        values[idx] += value;
    }

    /**
     * Subtracts the given value from the element at the given position.
     *
     * @param val the value to subtract
     * @param fourth the index in the fourth dimension
     * @param z the channel index within that block
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void sub(final float val, final int fourth, final int z, final int row, final int col) {
        final int idx = fourth * rows * cols * depth + z * rows * cols + col * rows + row;
        // final int idx = fourth * rows * cols * depth + z * rows * cols + row * cols + col;
        values[idx] -= val;
    }

    /**
     * Returns a deep copy of this tensor.
     *
     * <p>Use this method rather than {@link #clone()}, which this class does
     * not override and which returns a plain {@link TensorBase}.
     *
     * @return a new {@code Tensor4D} with the same size and values
     */
    @Override
    public TensorBase copy() {
        Tensor4D newTensor = new Tensor4D(fourthDim, depth, rows, cols);
        System.arraycopy(this.values, 0, newTensor.values, 0, this.values.length);
        return newTensor;
    }

    /**
     * Sets the values of this tensor from comma-separated numbers listed in the
     * order {@code (fourthDim, depth, rows, cols)}, row by row: all columns of
     * row 0 of channel 0 of block 0 come first.
     *
     * <p>Despite the name, nothing is transposed: the numbers are simply read
     * row by row instead of in storage order.
     *
     * <p>Every number, including the last one, must be followed by a comma, and
     * the string must contain at least {@link #numElements()} numbers. Extra
     * numbers are ignored.
     *
     * <p><strong>Warning:</strong> if the last number is not followed by a
     * comma, or there are too few numbers, this method never returns.
     *
     * @apiNote Used when importing convolutional filters.
     *
     * @param values comma-separated values, row by row
     * @throws NumberFormatException if a value is not a valid number
     */
    public void setValuesFromStringTransposed(String values) { // , int layoutOrd -> col, row ; nhw, nchw, nhwc
        // koji je layout u stringu a koji treba da bude u tenzoru
        // u stringu je layout row major
        // u tenzoru treba da je col major
        // po defaultu neka bude layoutOrd=0 row major, a layoutOrd=1 col major
        // problem je sto nije isti layout u tf exportu i u dn, mozda najbolje da resim export da bude kako treba
        int startPos = 0, nextPos = 0;
        int idx = 0, r = 0, c = 0, d = 0, ch = 0;
        // rows and cols are available from attributes of this tensor
        // r and c are rows and columns from string

//        while(nextPos != -1) {  // da li je ovo uslov 1728, a ne zarez
        while (idx < rows * cols * depth * fourthDim) {  // da li je ovo uslov 1728, a ne zarez
            nextPos = values.indexOf(",", startPos);
            if (nextPos == -1) {
                continue; // potencijalni bug za psolednju vrednost, radi dobro jer ima zarez pre biases
            }
            String strVal = values.substring(startPos, nextPos);
            float val = Float.parseFloat(strVal.trim());

            if (c == cols) { // ako si prosao poslednju kolonu predji u novi red
                c = 0;
                r++;
                if (r == rows) { // problem je sto ovde preskace poslednju vrednost u matrici i ne postavlja je
                    r = 0;  // idem na sledeci filter to je depth     
                    d++;
                    if (d == depth) {
                        d = 0;
                        ch++;
                    }
                }
            }

            this.set(val, ch, d, r, c); // ovde uradi transpose -@fix ovo obavezno promeni            

            startPos = nextPos + 1;
            idx++; // brojac vrednosti iz fajla            
            c++;

        }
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

    /**
     * Returns the number of channels in each block.
     *
     * @return the depth of this tensor
     */
    public final int depth() {
        return depth;
    }

    /**
     * Returns the size of the fourth (outermost) dimension, such as the number
     * of filters or samples.
     *
     * @return the size of the fourth dimension
     */
    public int fourthDim() {
        return fourthDim;
    }

    // tf layout weights[kernel_height, kernel_width, kernel_depth, ch] CHW layout, fourth je ch, a z je filter depth
    // subchannel je 4 dimenzija - fourth
    // kopira sub channel ch u buffer dat kao parametar
    /**
     * Copies all values of one block (one filter or one sample) into the given
     * array, in storage order.
     *
     * @param ch the index in the fourth dimension
     * @param buff the array to copy into; must have at least
     *        {@code depth() * rows() * cols()} elements
     * @throws IndexOutOfBoundsException if {@code ch} is out of range or
     *         {@code buff} is too short
     */
    public final void copy3DSubChannel(final int ch, final float[] buff) {
        final int channelSize = rows * cols * depth; // za 4d tenzore velicina kanala rows * cols * depth
        System.arraycopy(values, ch * channelSize, buff, 0, channelSize);
    }

    void setRow(float[] rowData, int fourthIdx, int depthIdx, int rowIdx) {
        if (rowData.length != cols) {
            throw new RuntimeException("Row length does not match the number of tensor columns:" + rowData.length);
        }
        if (rowIdx >= rows) {
            throw new RuntimeException("Row index is greater then the  number of tensor rows:" + rowIdx);
        }
        if (depthIdx >= depth) {
            throw new RuntimeException("Depth index is greater then the  number of tensor depth:" + depthIdx);
        }
        if (fourthIdx >= fourthDim) {
            throw new RuntimeException("Fourth index is greater then the fourth din of tensor:" + fourthIdx);
        }

        for (int col = 0; col < rowData.length; col++) {
            set(rowData[col], fourthIdx, depthIdx, rowIdx, col);
        }
    }

    /**
     * Copies the given values into one block of this tensor, such as one sample
     * of a batch, starting at the beginning of that block. The values must be
     * in storage order.
     *
     * <p>{@code newValues} must have at most {@code depth() * rows() * cols()}
     * elements; otherwise the result is unspecified.
     *
     * @param batchItemIdx the index in the fourth dimension
     * @param newValues the values to copy
     */
    public void setValuesAt(int batchItemIdx, float[] newValues) {
        final int dstIdx = batchItemIdx * rows * cols * depth; // za 4d tenzore velicina kanala rows * cols * depth
        System.arraycopy(newValues, 0, this.values, dstIdx, newValues.length);
    }

    /**
     * Reads a tensor from a text file written by {@link #toFile(String)}.
     * The file lists one row per line, in the order
     * {@code (fourthDim, depth, rows)}, after a header like this:
     *
     * <pre>
     * dims:4
     * shape:2,3,5,5
     * values:
     * </pre>
     *
     * @param filePath the path of the file to read
     * @return a new tensor with the values from the file
     * @throws DeepNettsException if the file does not describe a 4D tensor
     * @throws IOException if the file cannot be read
     * @throws NumberFormatException if a value is not a valid number
     * @see Tensors#fromFile(String)
     */
    public static Tensor4D fromFile(String filePath) throws IOException {
        Path path = Paths.get(filePath);
        List<String> lines = Files.readAllLines(path);

        String dimLine = lines.get(0);
        String dimStr = dimLine.substring(dimLine.lastIndexOf(":") + 1).trim();
        int dim = Integer.parseInt(dimStr);

        String shapeStr = lines.get(1);
        shapeStr = shapeStr.substring(shapeStr.lastIndexOf(":") + 1).trim();
        int[] shape = parseInts(shapeStr);

        if (dim == 4) {
            final int fourthDim = shape[0];
            final int depth = shape[1];
            final int rows = shape[2];
            final int cols = shape[3];

            Tensor4D tensor = new Tensor4D(fourthDim, depth, rows, cols);

            int lineIndex = 3; // preskačemo prve 3 linije (dims, shape, values:)

            for (int b = 0; b < fourthDim; b++) {
                for (int ch = 0; ch < depth; ch++) {
                    for (int r = 0; r < rows; r++) {

                        float[] row = parseFloats(lines.get(lineIndex));

                        tensor.setRow(row, b, ch, r);
                        lineIndex++;
                    }
                }
            }

            return tensor;
        }

        throw new DeepNettsException("Error reading 4D tensor from file: " + filePath);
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
            writer.write("dims:4\n");
            writer.write(String.format("shape:%d,%d,%d,%d\n",
                    this.fourthDim(), this.depth(), this.rows(), this.cols()));
            writer.write("values:\n");

            for (int f = 0; f < this.fourthDim(); f++) {
                for (int z = 0; z < this.depth(); z++) {
                    for (int row = 0; row < this.rows(); row++) {
                        for (int col = 0; col < this.cols(); col++) {
                            float val = this.get(f, z, row, col);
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

}
