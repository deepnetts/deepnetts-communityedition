package deepnetts.util;

import deepnetts.tensor.TensorBase;
import deepnetts.data.Preprocessing;
import deepnetts.tensor.Tensor;
import java.io.Serializable;


/**
 * Preprocessing for image inputs at prediction time: inverts pixels
 * and/or subtracts a mean image, the same way the training images were
 * prepared.
 *
 * <pre>{@code
 * ImagePreprocessing prep = new ImagePreprocessing();
 * prep.setInvertPixels(true);
 * prep.setEnabled(true);           // does nothing until enabled
 * network.setPreprocessing(prep);
 * }</pre>
 *
 * @since 4.0.0
 */
public class ImagePreprocessing implements Preprocessing<Tensor>, Serializable {
    /**
     * Whether to subtract the mean image.
     *
     * @serial
     */
    private boolean subMean=false;  
    /**
     * Whether to replace each value v with 1 &minus; v.
     *
     * @serial
     */
    private boolean invertPixels=false;
    /**
     * Not used.
     *
     * @serial
     */
    private boolean scaleImage=false;
    /**
     * The mean image to subtract.
     *
     * @serial
     */
    private TensorBase mean;
    /**
     * Whether {@link #apply} does anything.
     *
     * @serial
     */
    private boolean isEnabled=false;
    
    // mozda konvolucionoj da dodam setInput(BufferedImage), a sta  sa Bitmapom?
    // to treba da se desi u exImage-u mozda najbolje sve prebaciti tamo?
    /**
     * Prepares an input in place: first inverts the pixels, then subtracts
     * the mean, as configured. Does nothing unless enabled.
     *
     * @param input the input; values from 0 to 1
     */
    @Override
    public void apply(Tensor input) {
        if (!isEnabled) return;
        
        // if invert: 1-pix
        if (invertPixels) {            
            float[] values = input.getValues();
            for(int i=0; i<values.length; i++) {
                values[i] = 1 - values[i];
            }
        }
        
        // how to scale image - must be done before this - probably in image Classifier        
        
        // sub mean 
        if (subMean) {
            ((TensorBase)input).sub(mean);
        }        
    }

    /**
     * Returns whether the mean image is subtracted.
     *
     * @return {@code true} if the mean is subtracted
     */
    public boolean isSubMean() {
        return subMean;
    }

    /**
     * Sets whether to subtract the mean image.
     *
     * @param subMean {@code true} to subtract it; then a mean must be set
     *        with {@link #setMean}, otherwise the result is unspecified
     */
    public void setSubMean(boolean subMean) {
        this.subMean = subMean;
    }

    /**
     * Returns whether pixels are inverted.
     *
     * @return {@code true} if pixels are inverted
     */
    public boolean isInvertPixels() {
        return invertPixels;
    }

    /**
     * Sets whether to replace each value v with 1 &minus; v.
     *
     * @param invertPixels {@code true} to invert
     */
    public void setInvertPixels(boolean invertPixels) {
        this.invertPixels = invertPixels;
    }

    /**
     * Returns the mean image.
     *
     * @return the mean, or {@code null} if not set
     */
    public TensorBase getMean() {
        return mean;
    }

    /**
     * Sets the mean image, usually the one computed from the training set.
     *
     * @param mean the mean; same shape as the inputs
     */
    public void setMean(TensorBase mean) {
        this.mean = mean;
    }

    /**
     * Returns whether preprocessing is on.
     *
     * @return {@code true} if on; {@code false} by default
     */
    public boolean isEnabled() {
        return isEnabled;
    }

    /**
     * Turns preprocessing on or off.
     *
     * @param enabled {@code true} to turn it on
     */
    public void setEnabled(boolean enabled) {
        this.isEnabled = enabled;
    }
             
}
