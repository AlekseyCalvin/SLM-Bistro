import AppKit

// Compact readings; each value carries its own hover definition.
final class NativeMonitorView:NSStackView {
    private var fields:[String:NSTextField]=[:]
    private let grid=DataGrid(value:[],headers:["Process","PID","Footprint · MiB","RSS · MiB","CPU · %","Read / write · MB/s"],height:190)
    override init(frame:NSRect){
        super.init(frame:frame);orientation = .vertical;alignment = .leading;spacing=7;edgeInsets=NSEdgeInsets(top:12,left:14,bottom:12,right:14)
        func row(_ names:[(String,String)]){
            let s=stack(.horizontal,15);s.alignment = .centerY
            for (key,tip) in names{let item=label("\(key) —",12);item.font=mono(11);item.toolTip=tip;s.addArrangedSubview(item);fields[key]=item}
            addArrangedSubview(s);s.widthAnchor.constraint(equalTo:widthAnchor,constant:-28).isActive=true
        }
        row([("Bistro","Sum of physical footprints of identified Bistro processes."),("Mac RAM","Applications, wired memory and compressed memory across this Mac."),("Swap","Memory stored on the startup disk.")])
        row([("CPU","Process CPU time as a share of all logical cores."),("Pressure","macOS memory pressure."),("Apps","Estimated working memory of all applications."),("Wired","System and driver memory kept in RAM."),("Compressed","Physical RAM occupied by compressed pages."),("File cache","Recently read files that macOS can reclaim.")])
        addArrangedSubview(grid.view);grid.view.widthAnchor.constraint(equalTo:widthAnchor,constant:-28).isActive=true
        let tips=["Bistro process and PID.","Process identifier.","macOS physical footprint, including compressed and charged graphics memory.","Resident pages, including shared libraries.","Process CPU time as a share of all logical cores.","Change in process disk counters, MB/s."]
        for (column,tip) in zip(grid.table.tableColumns,tips){column.headerToolTip=tip}
        row([("P cores","Average whole-Mac performance-core activity."),("E cores","Average whole-Mac efficiency-core activity."),("GPU","Whole-Mac GPU activity and driver memory; unified memory overlaps RAM."),("Thermal","macOS thermal state."),("Swap in / out","Whole-Mac swap-in and swap-out rates, MB/s.")])
        row([("Cores","Whole-Mac activity for each logical core."),("MLX active","Current MLX allocations, included in the runtime footprint."),("MLX pool","Freed MLX buffers retained for reuse."),("MLX peak","Peak MLX allocation since the last reset.")])
        row([("Library","Allocated bytes, budget and measured sequential read/write speed for the library."),("Work cache","Allocated bytes, budget and measured sequential read/write speed for the work cache.")])
        row([("Volumes","Free and total space on mounted volumes.")])
        row([("Load headroom","Estimated memory available for a model load."),("Cache headroom","Estimated spare memory for caches."),("Safety allowance","Memory caches leave for other work."),("Load floor","Memory reserved while loading; these estimates overlap.")])
    }
    required init?(coder:NSCoder){fatalError()}
    private func number(_ value:Any?,_ digits:Int=1)->String{guard let x=value as? NSNumber else{return "—"};return String(format:"%.*f",digits,x.doubleValue)}
    private func size(_ value:Any?)->String{guard let x=value as? NSNumber else{return "—"};let n=x.doubleValue;return n<1 ? String(format:"%.0f MiB",n*1024) : String(format:"%.2f GiB",n)}
    private func set(_ key:String,_ value:String){fields[key]?.stringValue=key+" "+value}
    func update(_ d:[String:Any]){
        let m=d["mem"] as? [String:Any] ?? [:],c=d["cpu"] as? [String:Any] ?? [:],g=d["gpu"] as? [String:Any] ?? [:],app=d["app"] as? [String:Any] ?? [:]
        set("Bistro",size(app["footprint_gb"])+(app["complete"] as? Bool == false ? " subtotal" : ""));set("Mac RAM",size(m["used_gb"])+" / "+size(m["total_gb"]));set("Swap",size(m["swap_used_gb"]))
        set("CPU",number(app["cpu_pct"])+"%");set("Pressure",string(m["pressure"]));set("Apps",size(m["app_gb"]));set("Wired",size(m["wired_gb"]));set("Compressed",size(m["compressed_gb"]));set("File cache",size(m["cached_gb"]))
        let rows=(d["processes"] as? [[String:Any]] ?? []).map{p -> [Any] in
            [string(p["role"]),p["pid"] ?? null,p["footprint_known"] as? Bool == false ? "—" : number((p["footprint_gb"] as? NSNumber).map{$0.doubleValue*1024}),number((p["rss_gb"] as? NSNumber).map{$0.doubleValue*1024}),number(p["cpu_pct"]),p["io_known"] as? Bool == false ? "—" : number(p["read_mbps"])+" / "+number(p["write_mbps"])]
        };grid.update(rows)
        set("P cores",number(c["p_pct"],0)+"%");set("E cores",number(c["e_pct"],0)+"%");set("GPU",number(g["util_pct"],0)+"% · "+size(g["in_use_gb"]));set("Thermal",string(d["thermal"]));set("Swap in / out",number(d["swap_in_mbps"])+" / "+number(d["swap_out_mbps"])+" MB/s")
        let cores=(c["per"] as? [NSNumber] ?? []).enumerated().map{"\($0.offset+1):\(number($0.element,0))%"}.joined(separator:"  ");set("Cores",cores.isEmpty ? "—" : cores)
        let mlx=d["mlx"] as? [String:Any] ?? [:];set("MLX active",size(mlx["active_gb"]));set("MLX pool",size(mlx["cache_gb"]));set("MLX peak",size(mlx["peak_gb"]))
        let storage=d["storage"] as? [String:[String:Any]] ?? [:]
        for (name,key) in [("Library","root"),("Work cache","fast")] {let item=storage[key] ?? [:],speed=item["speed"] as? [NSNumber] ?? [];let limit=(item["budget_gb"] as? NSNumber)?.doubleValue ?? 0
            let rate=speed.count>=2 ? " · R "+number(speed[1],0)+" / W "+number(speed[0],0)+" MB/s" : " · speed pending"
            set(name,size((item["allocated_bytes"] as? NSNumber).map{$0.doubleValue/1073741824})+" / "+(limit>0 ? number(limit,0)+" GiB" : "unlimited")+rate)
            if let path=item["path"] as? String{fields[name]?.toolTip=path+". Allocated disk bytes, budget and sequential speed."}
        }
        let volumes=(d["vol"] as? [[String:Any]] ?? []).map{string($0["name"])+" "+size($0["free_gb"])+" free / "+size($0["total_gb"])}.joined(separator:" · ");set("Volumes",volumes.isEmpty ? "—" : volumes)
        let fit=d["fit"] as? [String:Any] ?? [:]
        for (label,key) in [("Load headroom","available"),("Cache headroom","spare"),("Safety allowance","reserve"),("Load floor","floor")]{set(label,size((fit[key] as? NSNumber).map{$0.doubleValue/1073741824}))}
    }
}
