package deepnetts.data.norm;

import deepnetts.tensor.TensorBase;
import java.io.Serializable;
import javax.visrec.ml.data.DataSet;
import deepnetts.data.MLDataItem;
import javax.visrec.ml.data.preprocessing.Scaler;

/**
 * Base class for scalers. A scaler is created from a data set, learns the
 * values it needs from it, and then scales data sets with
 * {@link #apply(DataSet)} and single inputs with
 * {@link #scaleInput(TensorBase)}.
 *
 * <p>Scalers are serializable, so they can be saved with the network.
 *
 * @since 4.0.0
 */
public abstract class AbstractScaler implements Scaler<DataSet<MLDataItem>>, Serializable {
    
    /**
     * Scales one input in place, the same way the scaler scales the inputs
     * of a data set. Call it on each input before you predict.
     *
     * @param input the input; must have the shape of the data set's inputs,
     *        otherwise the result is unspecified
     */
    public abstract void scaleInput(TensorBase input);       
    
}

