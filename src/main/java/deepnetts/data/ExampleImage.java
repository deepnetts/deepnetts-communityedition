/**
 *  DeepNetts is pure Java Deep Learning Library with support for Backpropagation
 *  based learning and image recognition.
 *
 *  Copyright (C) 2017  Zoran Sevarac <sevarac@gmail.com>
 *
 *  This file is part of DeepNetts.
 *
 *  DeepNetts is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.package deepnetts.core;
 */

package deepnetts.data;

import deepnetts.util.ImageUtils;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.TensorBase;
import java.awt.image.BufferedImage;
import java.awt.image.Raster;
import java.io.File;
import java.io.IOException;
import javax.imageio.ImageIO;

/**
 * One labeled image: its pixels as a tensor, and its label.
 *
 * <p>The input is a {@link Tensor3D} of shape (channels, height, width).
 * Each value is a color channel divided by 255, so between 0 and 1;
 * channel 0 is red, 1 green, 2 blue. Alpha is ignored. Inside a channel
 * the pixels are stored column by column: pixel (x, y) is at index
 * {@code x * height + y}.
 *
 * <pre>{@code
 * ExampleImage image = new ExampleImage(new File("cat1.png"), "cat");
 * }</pre>
 *
 * <p>The target output is not set by the constructors; {@link ImageSet}
 * sets it from the label.
 *
 * @since 4.0.0
 */
public class ExampleImage implements MLDataItem {

    /**
     * Image dimensions - width and height
     */
    private final int width, height;   // dont need this here , maybe only in dataset

    /**
     * Image label, a concept to map to this image
     */
    private final String label;

    /**
     * Desired network output - maybe its better to use  int - output index with
     * 1 ? lesss memory for huge data sets - TODO: use int here
     */
    private TensorBase targetOutput; // output vector depends on number of classes- this could be int in order to save memory

    private float error;
    
    /**
     * Transformed RGB values of Image pixels
     * used as an input for neural net
     */
    private float[] rgbVector;

    /**
     * The pixels as a tensor; shares its array with {@link #getRgbVector()}.
     */
    protected Tensor3D rgbTensor;

 //   private BufferedImage image;
    private File file;

    /**
     * Reads an image from a file, with 3 color channels.
     *
     * @param imgFile the image file name
     * @param label the label
     * @throws IOException if the file cannot be read
     * @see #ExampleImage(File, String)
     */
    public ExampleImage(String imgFile, String label) throws IOException {
        this(new File(imgFile), label);
    }    
    
    /**
     * Reads an image from a file, with 3 color channels.
     *
     * @param imgFile the image file, in a format {@code ImageIO} can read
     *        (PNG, JPEG, BMP, GIF), otherwise the result is unspecified
     * @param label the label
     * @throws IOException if the file cannot be read
     */
    public ExampleImage(File imgFile, String label) throws IOException {
        this.label = label;
        this.file = imgFile;
        BufferedImage image = ImageIO.read(imgFile);
        width = image.getWidth();
        height = image.getHeight();

        createInputFromPixels(image, 3);
    }

    /**
     * Creates an example from an image, with 3 color channels.
     *
     * @param image the image
     * @param label the label
     */
    public ExampleImage(BufferedImage image, String label) {
       // this.image = image;
        this.label = label;
        width = image.getWidth();
        height = image.getHeight();

        createInputFromPixels(image, 3);
    }
    
    /**
     * Creates an example from an image with the given number of channels.
     *
     * @param image the image
     * @param label the label
     * @param channels 3 for color, or 1 to keep only the red channel (convert
     *        the image to grayscale first)
     */
    public ExampleImage(BufferedImage image, String label, int channels) {
       // this.image = image;
        this.label = label;
        width = image.getWidth();
        height = image.getHeight();

        createInputFromPixels(image, channels);
    }    
    
    /**
     * Creates an example from an image that was read from a file and
     * possibly changed, such as scaled. The file is remembered for
     * {@link #getOriginalImageFromFile()}.
     *
     * @param originalImgFile the file the image came from
     * @param image the image to use
     * @param label the label
     */
    public ExampleImage(File originalImgFile, BufferedImage image, String label) {
        this(image, label);
        this.file = originalImgFile;
    }
    
    /**
     * Creates an example without a label, with 3 color channels, for example
     * to make a prediction.
     *
     * @param image the image
     */
    public ExampleImage(BufferedImage image) {
        this(image, null);
    }    
    
    /**
     * Creates an example from an image, first scaling it to the given size if
     * it has a different size.
     *
     * @param image the image
     * @param label the label
     * @param targetWidth the width to scale to
     * @param targetHeight the height to scale to
     * @throws IOException not thrown; declared only
     */
    public ExampleImage(BufferedImage image, String label, int targetWidth, int targetHeight) throws IOException {
      //  this.image = image;
        this.label = label;
        width = targetWidth;
        height = targetHeight;  
        
        // if specified image does not fit given dimsnsions scale image
        if (image.getWidth() != targetWidth || image.getHeight() != targetHeight) {
            image = ImageUtils.scaleImage(image, targetWidth, targetHeight);
        }
      
        createInputFromPixels(image, 3);
    }    
    
    /**
     * Fills the input tensor from the image's pixels.
     *
     * @param image the image
     * @param channels 3 for red, green and blue, or 1 for red only
     */
    protected void createInputFromPixels(BufferedImage image, int channels) {
        rgbVector = new float[width * height * channels];

        // ako image nije sRGB
        if (image.getType() != BufferedImage.TYPE_INT_ARGB) {
            BufferedImage imageCopy = new BufferedImage(image.getWidth(), image.getHeight(), BufferedImage.TYPE_INT_ARGB);
            imageCopy.getGraphics().drawImage(image, 0, 0, null);
            image = imageCopy;
        }
        Raster raster = image.getRaster();
        float[] pixel = null;

        // fill tensor from pixels (this should be in NCHW or NHWC format?) @fixlayout
        // pa ovaj je vec u chw? rzmisli u kom je ovaj formatu? N trenutno nema
        // ovako je bilo
        // nchw row major
//        for (int y = 0; y < height; y++) { // samo zameni redosled ova dva i dole index za rgb
//            for (int x = 0; x < width; x++) {
//                pixel = raster.getPixel(x, y, pixel); // get as butes
//
//                rgbVector[y * width + x] = pixel[0] / 255.0f; // ovo je row major 
//                if (channels>1) {
//                    rgbVector[width * height + y * width + x] = pixel[1] / 255.0f;
//                    rgbVector[2 * width * height + y * width + x] = pixel[2] / 255.0f;
//                }
//            }
//        }
        
        // ovo je column major NCHW
        for (int x = 0; x < width; x++) {
            for (int y = 0; y < height; y++) { // samo zameni redosled ova dva i dole index za rgb
                pixel = raster.getPixel(x, y, pixel); // get as butes

                rgbVector[x * height + y] = pixel[0] / 255.0f; // ovo je column major  HW
                if (channels>1) {
                    rgbVector[width * height + x * height + y] = pixel[1] / 255.0f; // ovo je chw layout
                    rgbVector[2 * width * height + x * height + y] = pixel[2] / 255.0f;
                }
            }
        }

        rgbTensor = new Tensor3D(channels, height, width, rgbVector); 
    }
    
    /**
     * Inverts the pixel values in place: each value <i>v</i> becomes
     * {@code 1 - v}.
     */
    public void invert() {
        for (int i = 0; i < rgbVector.length; i++) {
            rgbVector[i] = 1 - rgbVector[i];
        }
    }

    @Override
    public TensorBase getTargetOutput() {
        return targetOutput;
    }

    /**
     * Returns the pixel values: the input tensor's own array.
     *
     * @return the array (not a copy)
     */
    public float[] getRgbVector() {
        return rgbVector;
    }

    // set this internally using utility method
    /**
     * Sets the output the network should give for this image, usually the
     * one-hot vector of the label.
     *
     * @param targetOutput the target
     */
    public final void setTargetOutput(TensorBase targetOutput) {
        this.targetOutput = targetOutput;
    }

    /**
     * Returns the image width.
     *
     * @return the width in pixels
     */
    public int getWidth() {
        return width;
    }

    /**
     * Returns the image height.
     *
     * @return the height in pixels
     */
    public int getHeight() {
        return height;
    }

    /**
     * Returns the label.
     *
     * @return the label, or {@code null} if none was given
     */
    public String getLabel() {
        return label;
    }

    /**
     * Returns the pixels as a (channels, height, width) tensor.
     *
     * @return the input tensor (not a copy)
     */
    @Override
    public Tensor3D getInput() {
        return rgbTensor;
    }

    /**
     * Returns the file the image was read from.
     *
     * @return the file, or {@code null} if the image did not come from a
     *         file
     */
    public File getFile() {
        return file;
    }
    
    /**
     * Reads the original image again from its file.
     *
     * @return the image as stored in the file
     * @throws IllegalStateException if the image did not come from a file
     * @throws IOException if the file cannot be read
     */
    public BufferedImage getOriginalImageFromFile() throws IOException {
        if (file == null) {
            throw new IllegalStateException("Image file has never been set in previous usage!");
        }
        
        return ImageIO.read(file);
    }

//    public BufferedImage getImage() {
//        return image;
//    }

    @Override
    public float getError() {
        return error;
    }

    @Override
    public void setError(float error) {
        this.error = error;
    } 

   

}
