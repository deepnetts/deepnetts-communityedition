/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/Classes/Class.java to edit this template
 */
package deepnetts.tensor;

   // ovo prebaci u tensor base najverovatnije - na osnovu ovoga zna sta koja pozicija u shapu predstavlja, ili mozda nije potrebno nego je to samo fizicki layout - razmis
import java.io.Serializable;

    // ovo zapravo nije fizicki nego logicki layut u smislu redolseda dimenzija/indeksa u shape-u
  // na osnovu ovoga zna kako da izracuna idx - proveri kako radu cudnn, tf i pt i uradi najslicnije sto moze
    // gde mi ovo treba? u shapeu?
   /**
    * The order of the batch, channel, row and column dimensions in a 4D shape.
    * For example, in {@link #NCHW} the batch index comes first and the column
    * index last.
    *
    * <p><strong>Not used yet.</strong> This class is a placeholder for planned
    * support of different layouts. Tensors currently always use the order
    * described in the {@linkplain deepnetts.tensor package description}, and no
    * tensor or layer reads a {@code Layout}.
    *
    * @since 4.0.0
    */
   public class Layout implements Serializable {
       /**
        * Batch, channels, height (rows), width (columns): the order Deep Netts
        * uses for its shapes.
        */
       public static final Layout NCHW = new Layout(0, 1, 2, 3);
       /**
        * Batch, height (rows), width (columns), channels: the order TensorFlow
        * uses by default.
        */
       public static final Layout NHWC = new Layout(0, 3, 1, 2);
       
       /**
        * The positions of the batch ({@code nIdx}), channel ({@code cIdx}), row
        * ({@code hIdx}) and column ({@code wIdx}) dimensions in a shape.
        *
        * @serial
        */
       public final int nIdx, cIdx,  hIdx, wIdx;   
       // batchIdx, rowIdx, colIdx, chIdx
        
        /**
         * Creates a layout with the given positions for each dimension.
         *
         * @param nIdx the position of the batch dimension
         * @param cIdx the position of the channel dimension
         * @param hIdx the position of the row (height) dimension
         * @param wIdx the position of the column (width) dimension
         */
        public Layout(int nIdx, int cIdx, int hIdx, int wIdx) {
            this.nIdx = nIdx;
            this.cIdx = cIdx;
            this.hIdx = hIdx;
            this.wIdx = wIdx;
        }

   }
