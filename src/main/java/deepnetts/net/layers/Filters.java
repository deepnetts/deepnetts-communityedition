package deepnetts.net.layers;


/**
 * Factory methods for {@link Filter}.
 *
 * @since 4.0.0
 */
public class Filters {
    
    
    /**
     * Returns a new square filter with a stride of 1.
     *
     * @param size the width and height of the filter
     * @return a new filter
     */
    public static Filter ofSize(int size) {
        Filter filter = new Filter(size);
        return filter;
    }    
    
    /**
     * Returns a new filter with the given width and height, and a stride of 1.
     *
     * @param width the width of the filter (number of columns)
     * @param height the height of the filter (number of rows)
     * @return a new filter
     */
    public static Filter ofSize(int width, int height) {
        Filter filter = new Filter(width, height);
        return filter;
    } 
    
    
       
}
