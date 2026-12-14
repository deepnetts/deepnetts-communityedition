package deepnetts.net.layers;

/**
 * The size and step of the filter of a convolutional or max pooling layer.
 * Create one with {@link Filters} and chain the setters:
 *
 * <pre>{@code
 * Filter f = Filters.ofSize(3).stride(2);   // 3 x 3 filter, step 2
 * }</pre>
 *
 * <p>Values are not checked.
 *
 * @see ConvolutionalLayer
 * @see MaxPoolingLayer
 * @see <a href="https://www.deepnetts.com/cookbook/lectures/06-convolutional-neural-networks/#convolution-and-feature-maps">Convolution
 *      and feature maps (lecture)</a>
 * @since 4.0.0
 */
public class Filter {
    private final int width, height;
    private int stride=1, padding, groups=1;

    /**
     * Creates a square filter.
     *
     * @param size the width and height of the filter
     */
    public Filter(int size) {
        this.width = size;
        this.height = size;
    }    
    
    /**
     * Creates a filter with the given width and height.
     *
     * @param width the width of the filter (number of columns)
     * @param height the height of the filter (number of rows)
     */
    public Filter(int width, int height) {
        this.width = width;
        this.height = height;
    }
 
    /**
     * Returns the width of this filter.
     *
     * @return the number of columns
     */
    public int getWidth() {
        return width;
    }

    /**
     * Returns the height of this filter.
     *
     * @return the number of rows
     */
    public int getHeight() {
        return height;
    }

    /**
     * Returns the step by which the filter moves across the input. The default
     * is 1.
     *
     * @return the stride
     */
    public int getStride() {
        return stride;
    }

    /**
     * Returns the padding. The default is 0.
     *
     * @implNote {@link ConvolutionalLayer} ignores this value: it always pads
     * by {@code (width - 1) / 2}, so that with a stride of 1 the output has
     * the same size as the input.
     *
     * @return the padding
     */
    public int getPadding() {
        return padding;
    }

    /**
     * Returns the number of filter groups. The default is 1.
     *
     * @implNote {@link ConvolutionalLayer} checks that the numbers of input and
     * output channels are divisible by this value, but otherwise doesn't use it
     * yet.
     *
     * @return the number of groups
     */
    public int getGroups() {
        return groups;
    }        
               
    /**
     * Sets the step by which the filter moves across the input.
     *
     * @param stride the stride
     * @return this filter, to allow chaining
     */
    public Filter stride(int stride) {
        this.stride = stride;
        return this;
    }
    
    /**
     * Sets the padding. See {@link #getPadding()}.
     *
     * @param padding the padding
     * @return this filter, to allow chaining
     */
    public Filter padding(int padding) {
        this.padding = padding;
        return this;
    }    
    
    /**
     * Sets the number of filter groups. See {@link #getGroups()}.
     *
     * @param groups the number of groups
     * @return this filter, to allow chaining
     */
    public Filter groups(int groups) {
        this.groups = groups;
        return this;
    }      
          
        
}
