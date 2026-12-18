if (-not ('LalaSystemPowerRequest' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

public static class LalaSystemPowerRequest
{
    // REASON_CONTEXT on Windows ARM64. The detailed-reason union member
    // reserves 24 bytes even when using the simple Unicode reason string.
    [StructLayout(LayoutKind.Explicit, Size = 32)]
    private struct ReasonContext
    {
        [FieldOffset(0)] public uint Version;
        [FieldOffset(4)] public uint Flags;
        [FieldOffset(8)] public IntPtr SimpleReasonString;
    }

    private const int SystemRequired = 1;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern SafeWaitHandle PowerCreateRequest(ref ReasonContext context);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool PowerSetRequest(SafeWaitHandle request, int type);

    [DllImport("kernel32.dll")]
    private static extern bool PowerClearRequest(SafeWaitHandle request, int type);

    public static SafeWaitHandle Open()
    {
        IntPtr reason = Marshal.StringToHGlobalUni("GLM-5.3-Flash-lala is serving in WSL.");
        try
        {
            var context = new ReasonContext { Version = 0, Flags = 1, SimpleReasonString = reason };
            SafeWaitHandle request = PowerCreateRequest(ref context);
            if (!request.IsInvalid && PowerSetRequest(request, SystemRequired))
                return request;
            int error = Marshal.GetLastWin32Error();
            request.Dispose();
            throw new Win32Exception(error);
        }
        finally
        {
            Marshal.FreeHGlobal(reason);
        }
    }

    public static void Close(SafeWaitHandle request)
    {
        try { PowerClearRequest(request, SystemRequired); }
        finally { request.Dispose(); }
    }
}
'@
}
