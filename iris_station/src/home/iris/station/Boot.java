package home.iris.station;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

/** Brings the page up after a boot on a device where this is not the home screen. */
public class Boot extends BroadcastReceiver {
    @Override
    public void onReceive(Context context, Intent intent) {
        if (!Intent.ACTION_BOOT_COMPLETED.equals(intent.getAction())) return;
        context.startActivity(
                new Intent(context, Station.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
    }
}
