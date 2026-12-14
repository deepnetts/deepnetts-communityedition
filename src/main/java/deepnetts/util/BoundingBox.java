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
    
package deepnetts.util;


/**
 * A rectangle around an object in an image, with a label and a score,
 * for object detection.
 *
 * <p>The box is given by its center, width and height. The min and max
 * corners are separate values that the constructors do not set.
 *
 * @implNote {@link #getYMax()} returns the x max value, and there is no
 *           getter for the x center or x max. Nothing in
 *           the library uses this class.
 * @since 4.0.0
 */
public final class BoundingBox {
    private int id; // bb id
    private int xCenter, yCenter, width, height;
    private int xMin, yMin, xMax, yMax;//  da bude cao mscocoi pascal voc
    private int classId;
    private String label; // class label
    //private List<String> classes; // odavde moze da izme label za class id
    // dodaj classId i mozda listu svih klasa da ucitava direktno iz coco i voc formata
    // kako ga uvezati sa ExampliImage da sadrzi listu BoundingBoxes kad ucitava

    private float score;    // ovo kad prepoznaje kod ucitavanja je nula
    

    /**
     * Creates a box with an id and a score.
     *
     * @param id the id
     * @param xCenter the x of the center, in pixels
     * @param yCenter the y of the center, in pixels
     * @param width the width, in pixels
     * @param height the height, in pixels
     * @param score how sure the detector is, usually 0 to 1
     */
    public BoundingBox(int id, int xCenter, int yCenter, int width, int height, float score) {
        this.id = id;
        this.xCenter = xCenter;
        this.yCenter = yCenter;
        this.width = width;
        this.height = height;
        this.score = score;
    }
    
    /**
     * Creates a box.
     *
     * @param xCenter the x of the center, in pixels
     * @param yCenter the y of the center, in pixels
     * @param width the width, in pixels
     * @param height the height, in pixels
     */
    public BoundingBox(int xCenter, int yCenter, int width, int height) {
        this.xCenter = xCenter;
        this.yCenter = yCenter;
        this.width = width;
        this.height = height;
    }
    
    // xMin, xMax, yMin, yMax
    
    /**
     * Creates a box with an id.
     *
     * @param id the id
     * @param xCenter the x of the center, in pixels
     * @param yCenter the y of the center, in pixels
     * @param width the width, in pixels
     * @param height the height, in pixels
     */
    public BoundingBox(int id, int xCenter, int yCenter, int width, int height) {
        this.id =id;
        this.xCenter = xCenter;
        this.yCenter = yCenter;
        this.width = width;
        this.height = height;
    }    
    
    /**
     * Creates a box with an id, a label and a score.
     *
     * @param id the id
     * @param xCenter the x of the center, in pixels
     * @param yCenter the y of the center, in pixels
     * @param width the width, in pixels
     * @param height the height, in pixels
     * @param label the class label
     * @param score how sure the detector is, usually 0 to 1
     */
    public BoundingBox(int id, int xCenter, int yCenter, int width, int height, String label, float score) {
        this.id = id;
        this.xCenter = xCenter;
        this.yCenter = yCenter;
        this.width = width;
        this.height = height;
        this.label = label;
        this.score = score;
    }    

    /**
     * Returns the y of the center.
     *
     * @return the y of the center
     */
    public int getYCenter() {
        return yCenter;
    }

    /**
     * Sets the y of the center.
     *
     * @param yCenter the y of the center
     */
    public void setYCenter(int yCenter) {
        this.yCenter = yCenter;
    }

    /**
     * Returns the x min value.
     *
     * @return the value, 0 unless set
     */
    public int getXMin() {
        return xMin;
    }

    /**
     * Sets the x min value.
     *
     * @param xMin the x min value
     */
    public void setXMin(int xMin) {
        this.xMin = xMin;
    }

    /**
     * Returns the y min value.
     *
     * @return the value, 0 unless set
     */
    public int getYMin() {
        return yMin;
    }

    /**
     * Sets the y min value.
     *
     * @param yMin the y min value
     */
    public void setYMin(int yMin) {
        this.yMin = yMin;
    }

    /**
     * Returns the x max value, despite the name.
     *
     * @return the x max value, 0 unless set
     */
    public int getYMax() {
        return xMax;
    }

    /**
     * Sets the x max value.
     *
     * @param xMax the x max value
     */
    public void setXMax(int xMax) {
        this.xMax = xMax;
    }

     /**
      * Sets the y max value; there is no getter for it.
      *
      * @param yMax the y max value; there is no getter for it
      */
     public void setYMax(int yMax) {
        this.yMax = yMax;
    }
    
    
    

    /**
     * Returns the width.
     *
     * @return the width
     */
    public int getWidth() {
        return width;
    }

    /**
     * Returns the height.
     *
     * @return the height
     */
    public int getHeight() {
        return height;
    }

    /**
     * Returns the score.
     *
     * @return the score, 0 unless set
     */
    public float getScore() {
        return score;
    }

    /**
     * Sets the class label.
     *
     * @param label the class label
     */
    public void setLabel(String label) {
        this.label = label;
    }

    /**
     * Returns the class label.
     *
     * @return the label, or {@code null} if not set
     */
    public String getLabel() {
        return label;
    }
    
    

    /**
     * Sets the score.
     *
     * @param score the score
     */
    public void setScore(float score) {
        this.score = score;
    }

    /**
     * Sets the id.
     *
     * @param id the id
     */
    public void setId(int id) {
       this.id = id;
    }    
    
    /**
     * Returns the id.
     *
     * @return the id
     */
    public int getId() {
        return id;
    }

    @Override
    public String toString() {
        return "BoundingBox{" + "id=" + id + ", xCenter=" + xCenter + ", y=" + yCenter + ", width=" + width + ", height=" + height + ", label=" + label + ", score=" + score + '}';
    }


    
    
    
    


}
